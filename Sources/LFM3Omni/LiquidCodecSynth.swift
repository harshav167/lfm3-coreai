import Accelerate
import Foundation

/// Exact fp32 LiquidCodec 24 kHz ISTFT + Hann streaming overlap-add matching `LiquidCodecISTFT`:
/// - `n_fft = 1280`, `win_length = 1280`, `hop_length = 320`, `stft_frame_stack = 6` -> `1920` samples/codec frame (`80 ms`)
/// - `trim = (1280 - 320) / 2 = 480`, `tail = 960`
/// - Uses exact BLAS `sgemm` inverse real DFT (`n_fft = 1280`, non-power-of-2) in `fp32` so batch & streaming match PyTorch `torch.fft.irfft` bit-accurately!
public final class LiquidCodecSynth: @unchecked Sendable {
    public static let sampleRate = 24_000
    public static let nFFT = 1280
    public static let hopLength = 320
    public static let nBins = nFFT / 2 + 1 // 641
    public static let trim = (nFFT - hopLength) / 2 // 480
    public static let tail = trim * 2 // 960

    private let window: [Float]
    private let windowSq: [Float]
    /// Inverse real DFT matrices `[1280, 641]` incorporating `1/N` normalization, `2x` interior-bin symmetry, and synthesis window!
    private let idftCosW: [Float]
    private let idftSinW: [Float]

    // Streaming overlap-add state
    private var audioTail: [Float]?
    private var envTail: [Float]?
    private var started = false

    public init(windowURL: URL) throws {
        let data = try Data(contentsOf: windowURL)
        guard data.count == Self.nFFT * MemoryLayout<Float>.size else {
            throw NSError(domain: "LiquidCodecSynth", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid istft_window.f32 size"])
        }
        let win: [Float] = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        self.window = win
        self.windowSq = win.map { $0 * $0 }

        var cosM = [Float](repeating: 0, count: Self.nFFT * Self.nBins)
        var sinM = [Float](repeating: 0, count: Self.nFFT * Self.nBins)
        let invN = 1.0 / Double(Self.nFFT)
        for n in 0..<Self.nFFT {
            let wn = Double(win[n]) * invN
            for k in 0..<Self.nBins {
                let scale = (k == 0 || k == Self.nBins - 1) ? wn : (2.0 * wn)
                let angle = 2.0 * Double.pi * Double(k * n) / Double(Self.nFFT)
                cosM[n * Self.nBins + k] = Float(scale * cos(angle))
                sinM[n * Self.nBins + k] = Float(-scale * sin(angle))
            }
        }
        self.idftCosW = cosM
        self.idftSinW = sinM
    }

    public func resetStream() {
        audioTail = nil
        envTail = nil
        started = false
    }

    /// Synthesize `(logMag, angle)` (`[641, nStftFrames]` row-major) into raw overlap-added `(audio, envelope)`.
    private func synthesizeRaw(logMag: [Float], angle: [Float], nFrames: Int) -> (audio: [Float], env: [Float]) {
        var re = [Float](repeating: 0, count: Self.nBins * nFrames)
        var im = [Float](repeating: 0, count: Self.nBins * nFrames)
        for i in 0..<(Self.nBins * nFrames) {
            let mag = expf(logMag[i])
            let ang = angle[i]
            re[i] = mag * cosf(ang)
            im[i] = mag * sinf(ang)
        }

        // windowed frames [1280, nFrames] = idftCosW * re + idftSinW * im
        var frames = [Float](repeating: 0, count: Self.nFFT * nFrames)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(Self.nFFT), Int32(nFrames), Int32(Self.nBins),
            1.0, idftCosW, Int32(Self.nBins), re, Int32(nFrames),
            0.0, &frames, Int32(nFrames)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(Self.nFFT), Int32(nFrames), Int32(Self.nBins),
            1.0, idftSinW, Int32(Self.nBins), im, Int32(nFrames),
            1.0, &frames, Int32(nFrames)
        )

        let outSize = (nFrames - 1) * Self.hopLength + Self.nFFT
        var audio = [Float](repeating: 0, count: outSize)
        var env = [Float](repeating: 0, count: outSize)
        for t in 0..<nFrames {
            let off = t * Self.hopLength
            for n in 0..<Self.nFFT {
                audio[off + n] += frames[n * nFrames + t]
                env[off + n] += windowSq[n]
            }
        }
        return (audio, env)
    }

    /// Offline batch synthesis matching `LiquidCodecModel.decode(..., streaming_cache=None)`.
    public func synthesizeBatch(logMag: [Float], angle: [Float], nFrames: Int) -> [Float] {
        let (audio, env) = synthesizeRaw(logMag: logMag, angle: angle, nFrames: nFrames)
        let lo = Self.trim
        let hi = audio.count - Self.trim
        guard hi > lo else { return [] }
        var out = [Float](repeating: 0, count: hi - lo)
        for i in 0..<(hi - lo) {
            out[i] = audio[lo + i] / max(env[lo + i], 1e-12)
        }
        return out
    }

    /// Streaming chunk synthesis matching `LiquidCodecModel.decode(..., streaming_cache=..., finalize=...)`.
    public func synthesizeChunk(logMag: [Float], angle: [Float], nFrames: Int, finalize: Bool) -> [Float] {
        var audio: [Float]
        var env: [Float]
        if nFrames > 0 {
            (audio, env) = synthesizeRaw(logMag: logMag, angle: angle, nFrames: nFrames)
        } else {
            audio = [Float](repeating: 0, count: Self.tail)
            env = [Float](repeating: 0, count: Self.tail)
        }
        if let prevA = audioTail, let prevE = envTail {
            for i in 0..<Self.tail {
                audio[i] += prevA[i]
                env[i] += prevE[i]
            }
        }
        if !started {
            audio = Array(audio.dropFirst(Self.trim))
            env = Array(env.dropFirst(Self.trim))
            started = true
        }
        if finalize {
            audio = Array(audio.dropLast(Self.trim))
            env = Array(env.dropLast(Self.trim))
            audioTail = nil
            envTail = nil
        } else {
            audioTail = Array(audio.suffix(Self.tail))
            envTail = Array(env.suffix(Self.tail))
            audio = Array(audio.dropLast(Self.tail))
            env = Array(env.dropLast(Self.tail))
        }
        var out = [Float](repeating: 0, count: audio.count)
        for i in 0..<audio.count {
            out[i] = audio[i] / max(env[i], 1e-12)
        }
        return out
    }

    /// Write mono 24 kHz 16-bit PCM WAV file.
    public static func writeWAV(samples: [Float], sampleRate: Int = 24_000, to url: URL) throws {
        var pcm = [Int16](repeating: 0, count: samples.count)
        for i in 0..<samples.count {
            let clamped = max(-1.0, min(1.0, samples[i]))
            pcm[i] = Int16((clamped * 32767.0).rounded())
        }
        let dataBytes = UInt32(pcm.count * 2)
        var header = Data()
        func appendU32(_ v: UInt32) { var x = v.littleEndian; header.append(Data(bytes: &x, count: 4)) }
        func appendU16(_ v: UInt16) { var x = v.littleEndian; header.append(Data(bytes: &x, count: 2)) }
        header.append(contentsOf: "RIFF".utf8)
        appendU32(36 + dataBytes)
        header.append(contentsOf: "WAVEfmt ".utf8)
        appendU32(16)
        appendU16(1) // PCM
        appendU16(1) // mono
        appendU32(UInt32(sampleRate))
        appendU32(UInt32(sampleRate * 2))
        appendU16(2)
        appendU16(16)
        header.append(contentsOf: "data".utf8)
        appendU32(dataBytes)
        pcm.withUnsafeBytes { header.append(contentsOf: $0) }
        try header.write(to: url)
    }
}
