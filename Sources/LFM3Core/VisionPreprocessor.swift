import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

public struct LFM3VisionFrameInput: Sendable {
    public let hM: Int
    public let wM: Int
    /// Flattened `(1, hM, wM, 4, 1536)` float32 patches in 2x2 merge-block order.
    public let patches: [Float]
    public var numTokens: Int { hM * wM }

    public init(hM: Int, wM: Int, patches: [Float]) {
        self.hM = hM
        self.wM = wM
        self.patches = patches
    }
}

/// Upstream-faithful LFM3-VL / LFM3-Omni image & video preprocessor:
/// - Preserves raw RGB bytes (no ColorSync ICC conversion, matching `PIL.Image.open().convert("RGB")`)
/// - Exact PIL bicubic (`resample = 3`, Catmull-Rom `a = -0.5` with antialias support-scaling on downscale)
/// - Native aspect ratio rounded to multiples of 32 within `[shortestEdge, longestEdge]`
/// - Temporal-pair 3D patchify (`temporal_patch_size = 2`, `patch_size = 16`, `spatial_merge_size = 2`)
public enum LFM3VisionPreprocessor {
    public static let patchSize = 16
    public static let spatialMergeSize = 2
    public static let factor = 32 // patchSize * spatialMergeSize
    public static let temporalPatchSize = 2

    public static func loadCGImage(at url: URL) throws -> CGImage {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "LFM3VisionPreprocessor", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load image at \(url.path)"])
        }
        return cg
    }

    /// Decode `CGImage` to raw `RGB` uint8 bytes matching `PIL.Image.open().convert("RGB")` (no ICC shift).
    public static func extractRGBBytes(from image: CGImage) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let w = image.width
        let h = image.height
        guard w > 0, h > 0 else {
            throw NSError(domain: "LFM3VisionPreprocessor", code: 2, userInfo: [NSLocalizedDescriptionKey: "Empty image"])
        }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
        guard let ctx = CGContext(
            data: &rgba, width: w, height: h, bitsPerComponent: 8,
            bytesPerRow: w * 4, space: colorSpace, bitmapInfo: bitmapInfo
        ) else {
            throw NSError(domain: "LFM3VisionPreprocessor", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to create CGContext"])
        }
        let drawImage: CGImage
        if image.colorSpace?.model == .rgb, let untagged = image.copy(colorSpace: colorSpace) {
            drawImage = untagged
        } else {
            drawImage = image
        }
        ctx.interpolationQuality = .none
        ctx.draw(drawImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3] = rgba[i * 4]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return (rgb, w, h)
    }

    /// Exact `smart_resize` matching `image_processing_lfm3_vl.py`.
    public static func smartResize(
        height: Int, width: Int,
        factor: Int = 32,
        minPixels: Int = 65_536,
        maxPixels: Int = 2_097_152
    ) -> (Int, Int) {
        var hBar = max(factor, Int((Double(height) / Double(factor)).rounded(.toNearestOrEven)) * factor)
        var wBar = max(factor, Int((Double(width) / Double(factor)).rounded(.toNearestOrEven)) * factor)
        if hBar * wBar > maxPixels {
            let beta = sqrt(Double(height * width) / Double(maxPixels))
            hBar = max(factor, Int(floor(Double(height) / beta / Double(factor))) * factor)
            wBar = max(factor, Int(floor(Double(width) / beta / Double(factor))) * factor)
        } else if hBar * wBar < minPixels {
            let beta = sqrt(Double(minPixels) / Double(height * width))
            hBar = max(factor, Int(ceil(Double(height) * beta / Double(factor))) * factor)
            wBar = max(factor, Int(ceil(Double(width) * beta / Double(factor))) * factor)
        }
        return (hBar, wBar)
    }

    @inline(__always)
    private static func pilBicubicFilter(_ xIn: Double) -> Double {
        let a = -0.5
        let x = abs(xIn)
        if x < 1.0 {
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            return (((x - 5.0) * x + 8.0) * x - 4.0) * a
        }
        return 0.0
    }

    /// Exact PyTorch/torchvision `InterpolationMode.BICUBIC` (`antialias=True`) weights in Float32 (matching `Lfm3VlImageProcessorFast`).
    private static func bicubicAntialiasWeights(srcLen: Int, dstLen: Int) -> (starts: [Int], counts: [Int], weights: [Float]) {
        let scale = Float(srcLen) / Float(dstLen)
        let support: Float = scale >= 1.0 ? 2.0 * scale : 2.0
        let invScale: Float = scale >= 1.0 ? 1.0 / scale : 1.0
        let kSize = Int(ceil(support)) * 2 + 1
        var starts = [Int](repeating: 0, count: dstLen)
        var counts = [Int](repeating: 0, count: dstLen)
        var weights: [Float] = []
        weights.reserveCapacity(dstLen * kSize)

        for i in 0..<dstLen {
            let center = (Float(i) + 0.5) * scale
            let xmin = max(0, Int(floor(center - support)))
            let xmax = min(srcLen, Int(ceil(center + support)))
            starts[i] = xmin
            counts[i] = xmax - xmin
            var rowSum: Float = 0
            let base = weights.count
            for x in xmin..<xmax {
                let w = Float(pilBicubicFilter(Double((Float(x) - center + 0.5) * invScale)))
                weights.append(w)
                rowSum += w
            }
            if rowSum != 0 {
                let inv: Float = 1.0 / rowSum
                for j in base..<weights.count { weights[j] *= inv }
            }
        }
        return (starts, counts, weights)
    }

    @inline(__always)
    private static func clampRoundByte(_ v: Float) -> Float {
        if v <= 0 { return 0 }
        if v >= 255 { return 255 }
        return v.rounded(.toNearestOrEven)
    }

    /// Exact `torchvision` `uint8` `BICUBIC` `antialias=True` matching `Lfm3VlImageProcessorFast`.
    public static func resizePILBicubic(
        rgb: [UInt8], srcW: Int, srcH: Int, dstW: Int, dstH: Int
    ) -> [Float] {
        if srcW == dstW && srcH == dstH {
            return rgb.map { Float($0) }
        }
        var horiz: [Float]
        if srcW == dstW {
            horiz = rgb.map { Float($0) }
        } else {
            let wx = bicubicAntialiasWeights(srcLen: srcW, dstLen: dstW)
            horiz = [Float](repeating: 0, count: srcH * dstW * 3)
            var wOffX = [Int](repeating: 0, count: dstW)
            var acc = 0
            for dx in 0..<dstW { wOffX[dx] = acc; acc += wx.counts[dx] }
            for sy in 0..<srcH {
                let sRow = sy * srcW * 3
                let dRow = sy * dstW * 3
                for dx in 0..<dstW {
                    let s0 = wx.starts[dx]
                    let cnt = wx.counts[dx]
                    let wb = wOffX[dx]
                    var r: Float = 0, g: Float = 0, b: Float = 0
                    for k in 0..<cnt {
                        let w = wx.weights[wb + k]
                        let p = sRow + (s0 + k) * 3
                        r += Float(rgb[p]) * w
                        g += Float(rgb[p + 1]) * w
                        b += Float(rgb[p + 2]) * w
                    }
                    let dp = dRow + dx * 3
                    horiz[dp] = r
                    horiz[dp + 1] = g
                    horiz[dp + 2] = b
                }
            }
        }
        if srcH == dstH {
            return horiz.map(clampRoundByte)
        }
        let wy = bicubicAntialiasWeights(srcLen: srcH, dstLen: dstH)
        var out = [Float](repeating: 0, count: dstH * dstW * 3)
        var wOffY = [Int](repeating: 0, count: dstH)
        var acc = 0
        for dy in 0..<dstH { wOffY[dy] = acc; acc += wy.counts[dy] }
        for dy in 0..<dstH {
            let s0 = wy.starts[dy]
            let cnt = wy.counts[dy]
            let wb = wOffY[dy]
            let dRow = dy * dstW * 3
            for dx in 0..<dstW {
                var r: Float = 0, g: Float = 0, b: Float = 0
                for k in 0..<cnt {
                    let w = wy.weights[wb + k]
                    let p = ((s0 + k) * dstW + dx) * 3
                    r += horiz[p] * w
                    g += horiz[p + 1] * w
                    b += horiz[p + 2] * w
                }
                let dp = dRow + dx * 3
                out[dp] = clampRoundByte(r)
                out[dp + 1] = clampRoundByte(g)
                out[dp + 2] = clampRoundByte(b)
            }
        }
        return out
    }

    /// Preprocess a pair of RGB frames `(f0, f1)` (identical for a still image) into `(1, H_m, W_m, 4, 1536)`.
    /// Patch internal layout matches `image_processing_lfm3_vl.py`: `(C=3, T=2, pH=16, pW=16)` flattened!
    public static func patchifyFramePair(
        rgb0: [Float], rgb1: [Float], width: Int, height: Int
    ) -> LFM3VisionFrameInput {
        let hM = height / factor
        let wM = width / factor
        let patchDim = 3 * 2 * 16 * 16 // 1536
        var out = [Float](repeating: 0, count: hM * wM * 4 * patchDim)
        let scale: Float = 1.0 / 255.0

        var dst = 0
        for hm in 0..<hM {
            for wm in 0..<wM {
                for dh in 0..<2 {
                    for dw in 0..<2 {
                        let py0 = (hm * 2 + dh) * 16
                        let px0 = (wm * 2 + dw) * 16
                        for c in 0..<3 {
                            for t in 0..<2 {
                                let src = (t == 0) ? rgb0 : rgb1
                                for y in 0..<16 {
                                    let rowOff = (py0 + y) * width
                                    for x in 0..<16 {
                                        let v = src[(rowOff + px0 + x) * 3 + c] * scale
                                        out[dst] = (v - 0.5) * 2.0
                                        dst += 1
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return LFM3VisionFrameInput(hM: hM, wM: wM, patches: out)
    }

    public static func preprocessImage(
        _ image: CGImage,
        minPixels: Int = 65_536,
        maxPixels: Int = 2_097_152
    ) throws -> LFM3VisionFrameInput {
        let (rgb, w, h) = try extractRGBBytes(from: image)
        return preprocessRGBBytes(rgb: rgb, width: w, height: h, minPixels: minPixels, maxPixels: maxPixels)
    }

    public static func preprocessRGBBytes(
        rgb: [UInt8], width: Int, height: Int,
        minPixels: Int = 65_536,
        maxPixels: Int = 2_097_152
    ) -> LFM3VisionFrameInput {
        let (dstH, dstW) = smartResize(height: height, width: width, minPixels: minPixels, maxPixels: maxPixels)
        let resized = resizePILBicubic(rgb: rgb, srcW: width, srcH: height, dstW: dstW, dstH: dstH)
        return patchifyFramePair(rgb0: resized, rgb1: resized, width: dstW, height: dstH)
    }

    /// Exact 2D axial `rotate_half` RoPE matching `Lfm3VlVisionRotaryEmbedding`: returns `(cos, sin)` FP16 `[hM*wM*4*64]`.
    public static func computeAxialRoPE2D(hM: Int, wM: Int, theta: Double = 1_000_000.0) -> (cos: [Float16], sin: [Float16]) {
        let spatialDim = 32
        var invFreq = [Double](repeating: 0, count: 16)
        for i in 0..<16 {
            invFreq[i] = 1.0 / pow(theta, Double(i * 2) / Double(spatialDim))
        }
        let n = hM * wM * 4
        var cosOut = [Float16](repeating: 0, count: n * 64)
        var sinOut = [Float16](repeating: 0, count: n * 64)
        var idx = 0
        for hm in 0..<hM {
            for wm in 0..<wM {
                for dh in 0..<2 {
                    for dw in 0..<2 {
                        let hc = Double(hm * 2 + dh)
                        let wc = Double(wm * 2 + dw)
                        let base = idx * 64
                        for i in 0..<16 {
                            let fh = hc * invFreq[i]
                            let fw = wc * invFreq[i]
                            let ch = Float16(cos(fh)), sh = Float16(sin(fh))
                            let cw = Float16(cos(fw)), sw = Float16(sin(fw))
                            cosOut[base + i] = ch;      sinOut[base + i] = sh
                            cosOut[base + 16 + i] = cw; sinOut[base + 16 + i] = sw
                            cosOut[base + 32 + i] = ch; sinOut[base + 32 + i] = sh
                            cosOut[base + 48 + i] = cw; sinOut[base + 48 + i] = sw
                        }
                        idx += 1
                    }
                }
            }
        }
        return (cosOut, sinOut)
    }
}
