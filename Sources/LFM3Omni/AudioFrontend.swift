import Accelerate
import AVFoundation
import Foundation

/// Exact `Lfm3OmniFeatureExtractor` in native Swift + Accelerate (`vDSP`):
/// - `16 kHz` mono PCM -> `n_fft = 400`, `win_length = 400`, `hop_length = 160`, `center = false`
/// - Periodic Hann window matching `torch.hann_window(400)`
/// - `128` Slaney mel filterbank (`0..8000 Hz`, `norm = "slaney"`, `mel_scale = "slaney"`)
/// - `log10(power).clamp(min = -12.0)`, `(log_mel + 4.0) / 4.0`
public enum LFM3OmniAudioFrontend {
    public static let sampleRate = 16_000
    public static let nFFT = 400
    public static let hopLength = 160
    public static let nBins = nFFT / 2 + 1 // 201
    public static let nMels = 128
    public static let logFloor: Float = -12.0
    public static let normOffset: Float = 4.0
    public static let normDivisor: Float = 4.0

    /// Load audio file (WAV/MP3/M4A/FLAC/MP4 soundtrack) and resample to 16 kHz mono float32.
    public static func loadMono16k(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let inFormat = file.processingFormat
        let totalFrames = AVAudioFrameCount(file.length)
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: totalFrames) else {
            throw NSError(domain: "LFM3OmniAudioFrontend", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate audio buffer"])
        }
        try file.read(into: inBuf)

        guard let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false) else {
            throw NSError(domain: "LFM3OmniAudioFrontend", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid output audio format"])
        }
        if inFormat.sampleRate == Double(sampleRate) && inFormat.channelCount == 1, let ch = inBuf.floatChannelData?[0] {
            return Array(UnsafeBufferPointer(start: ch, count: Int(inBuf.frameLength)))
        }
        guard let converter = AVAudioConverter(from: inFormat, to: outFormat) else {
            throw NSError(domain: "LFM3OmniAudioFrontend", code: 3, userInfo: [NSLocalizedDescriptionKey: "Cannot create AVAudioConverter"])
        }
        let ratio = Double(sampleRate) / inFormat.sampleRate
        let outCap = AVAudioFrameCount(ceil(Double(inBuf.frameLength) * ratio)) + 64
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: outCap) else {
            throw NSError(domain: "LFM3OmniAudioFrontend", code: 4, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate resampled buffer"])
        }
        var consumed = false
        var convErr: NSError?
        converter.convert(to: outBuf, error: &convErr) { _, outStatus in
            if consumed {
                outStatus.pointee = .endOfStream
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if let e = convErr { throw e }
        guard let ch = outBuf.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength)))
    }

    private static func hzToMelSlaney(_ hz: Double) -> Double {
        let fMin = 0.0
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = (minLogHz - fMin) / fSp
        let logStep = log(6.4) / 27.0
        if hz >= minLogHz {
            return minLogMel + log(hz / minLogHz) / logStep
        }
        return (hz - fMin) / fSp
    }

    private static func melToHzSlaney(_ mel: Double) -> Double {
        let fMin = 0.0
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = (minLogHz - fMin) / fSp
        let logStep = log(6.4) / 27.0
        if mel >= minLogMel {
            return minLogHz * exp(logStep * (mel - minLogMel))
        }
        return fMin + fSp * mel
    }

    /// Precomputed `[128, 201]` Slaney mel filterbank matching `transformers.audio_utils.mel_filter_bank`.
    public static let slaneyMelFilters: [Float] = {
        let melMin = hzToMelSlaney(0.0)
        let melMax = hzToMelSlaney(Double(sampleRate) / 2.0)
        var melPts = [Double](repeating: 0, count: nMels + 2)
        for i in 0..<(nMels + 2) {
            melPts[i] = melMin + (melMax - melMin) * Double(i) / Double(nMels + 1)
        }
        let hzPts = melPts.map(melToHzSlaney)
        var fftFreqs = [Double](repeating: 0, count: nBins)
        for k in 0..<nBins {
            fftFreqs[k] = Double(k) * Double(sampleRate) / Double(nFFT)
        }
        var weights = [Float](repeating: 0, count: nMels * nBins)
        for m in 0..<nMels {
            let fLeft = hzPts[m]
            let fCenter = hzPts[m + 1]
            let fRight = hzPts[m + 2]
            let enorm = 2.0 / (fRight - fLeft)
            for k in 0..<nBins {
                let f = fftFreqs[k]
                let lower = (f - fLeft) / (fCenter - fLeft)
                let upper = (fRight - f) / (fRight - fCenter)
                let w = max(0.0, min(lower, upper)) * enorm
                weights[m * nBins + k] = Float(w)
            }
        }
        return weights
    }()

    /// Precomputed exact DFT cosine/sine matrices `[201, 400]` (matching non-power-of-2 `n_fft = 400` bit-accurately via BLAS `sgemm`).
    private static let dftCosSin: (cosM: [Float], sinM: [Float], window: [Float]) = {
        var win = [Float](repeating: 0, count: nFFT)
        for n in 0..<nFFT {
            // Periodic Hann window matching torch.hann_window(400, periodic=True)
            win[n] = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(n) / Double(nFFT)))
        }
        var cosM = [Float](repeating: 0, count: nBins * nFFT)
        var sinM = [Float](repeating: 0, count: nBins * nFFT)
        for k in 0..<nBins {
            for n in 0..<nFFT {
                let angle = 2.0 * Double.pi * Double(k * n) / Double(nFFT)
                cosM[k * nFFT + n] = Float(cos(angle))
                sinM[k * nFFT + n] = Float(-sin(angle))
            }
        }
        return (cosM, sinM, win)
    }()

    /// Compute `(mel: [Float] [128, T_mel], numFrames: Int, numAudioTokens: Int)` from 16 kHz mono PCM.
    public static func extractLogMel(samples: [Float]) -> (mel: [Float], numFrames: Int, numAudioTokens: Int) {
        let paddedLen: Int
        if samples.count < nFFT {
            paddedLen = nFFT
        } else {
            let rem = (samples.count - nFFT) % hopLength
            paddedLen = rem == 0 ? samples.count : samples.count + (hopLength - rem)
        }
        var wav = samples
        if wav.count < paddedLen {
            wav.append(contentsOf: repeatElement(Float(0), count: paddedLen - wav.count))
        }
        let nFrames = 1 + (paddedLen - nFFT) / hopLength
        let nTokens = (nFrames + 7) / 8

        let (cosM, sinM, win) = dftCosSin
        // Frame matrix X: [nFFT, nFrames] (row-major: x[n * nFrames + t])
        var framed = [Float](repeating: 0, count: nFFT * nFrames)
        for t in 0..<nFrames {
            let off = t * hopLength
            for n in 0..<nFFT {
                framed[n * nFrames + t] = wav[off + n] * win[n]
            }
        }

        // Real & Imag STFT via BLAS sgemm: [201, 400] x [400, nFrames] -> [201, nFrames]
        var realSpec = [Float](repeating: 0, count: nBins * nFrames)
        var imagSpec = [Float](repeating: 0, count: nBins * nFrames)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nBins), Int32(nFrames), Int32(nFFT),
            1.0, cosM, Int32(nFFT), framed, Int32(nFrames),
            0.0, &realSpec, Int32(nFrames)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nBins), Int32(nFrames), Int32(nFFT),
            1.0, sinM, Int32(nFFT), framed, Int32(nFrames),
            0.0, &imagSpec, Int32(nFrames)
        )

        // Power = real^2 + imag^2
        var power = [Float](repeating: 0, count: nBins * nFrames)
        vDSP_vsq(realSpec, 1, &realSpec, 1, vDSP_Length(power.count))
        vDSP_vsq(imagSpec, 1, &imagSpec, 1, vDSP_Length(power.count))
        vDSP_vadd(realSpec, 1, imagSpec, 1, &power, 1, vDSP_Length(power.count))

        // Mel = slaneyMelFilters [128, 201] x power [201, nFrames] -> [128, nFrames]
        var mel = [Float](repeating: 0, count: nMels * nFrames)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nMels), Int32(nFrames), Int32(nBins),
            1.0, slaneyMelFilters, Int32(nBins), power, Int32(nFrames),
            0.0, &mel, Int32(nFrames)
        )

        // log10(mel).clamp(min: -12.0), then (x + 4.0) / 4.0
        for i in 0..<mel.count {
            let v = mel[i]
            let lg = v > 0 ? log10f(v) : logFloor
            let clamped = max(logFloor, lg)
            mel[i] = (clamped + normOffset) / normDivisor
        }
        return (mel, nFrames, nTokens)
    }
}
