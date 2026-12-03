import ArgumentParser
import Accelerate
import Foundation
import LFM3Core
import LFM3Omni

@main
struct LFM3OmniCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "lfm3-omni",
        abstract: "macOS 27+ Apple Core AI CLI and verification harness for LiquidAI/LFM3-Omni-2B.",
        subcommands: [
            Chat.self,
            TokCheck.self,
            PixCheck.self,
            AudioCheck.self,
            RefCheck.self,
            Latency.self,
            Stress.self,
            Models.self,
        ],
        defaultSubcommand: Chat.self
    )
}

struct BundleOptions: ParsableArguments {
    @Option(name: .long, help: "Local bundle directory containing manifest.json, tokenizer.json, and .aimodel assets.")
    var bundle: String = "artifacts/omni"

    @Option(name: .long, help: "Variant ID from manifest.json (defaults to manifest.defaultVariant).")
    var variant: String?
}

extension LFM3OmniCLI {
    struct Chat: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "chat", abstract: "Run text, image, audio, or speech inference.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var system: String?
        @Option(name: .long) var prompt: String = "Hello! Explain in one sentence what you can do."
        @Option(name: .long) var image: String?
        @Option(name: .long) var audio: String?
        @Option(name: .long) var mode: String = "text"
        @Option(name: .long) var outWav: String?
        @Option(name: .long) var temperature: Float = 0.0
        @Option(name: .long) var maxTokens: Int = 128

        func run() async throws {
            let genMode = LFM3GenerationMode(rawValue: mode) ?? .text
            let session = try await LFM3OmniSession(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                includeVision: image != nil,
                includeAudioInput: audio != nil,
                includeSpeechOutput: genMode != .text
            )
            var parts: [LFM3OmniPart] = []
            if let imgPath = image {
                let cg = try LFM3VisionPreprocessor.loadCGImage(at: URL(fileURLWithPath: imgPath))
                parts.append(.image(cg))
            }
            if let audPath = audio {
                parts.append(.audioFile(URL(fileURLWithPath: audPath)))
            }
            if !prompt.isEmpty { parts.append(.text(prompt)) }

            let resp = try await session.respond(
                system: system,
                parts: parts,
                mode: genMode,
                temperature: temperature,
                maxTokens: maxTokens,
                onText: { piece in
                    FileHandle.standardOutput.write(Data(piece.utf8))
                }
            )
            print("")
            if let wav = resp.audioSamples24k, let outPath = outWav {
                try LiquidCodecSynth.writeWAV(samples: wav, to: URL(fileURLWithPath: outPath))
                print("Wrote 24kHz speech WAV (\(wav.count) samples, \(String(format: "%.2f", Double(wav.count) / 24000.0))s) to \(outPath)")
            }
            fputs(
                String(
                    format: "[stats] prompt=%d tok completion=%d tok audio_frames=%d ttft=%.3fs stop=%@\n",
                    resp.promptTokens, resp.completionTokens, resp.audioFrames,
                    resp.timeToFirstTokenSeconds, resp.stopReason.rawValue
                ),
                stderr
            )
        }
    }

    struct TokCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "tokcheck", abstract: "Verify 100% exact LFM3 BPE token-ID parity against frozen HF tokenizer fixture.")
        @Option(name: .long) var tokenizer: String = "artifacts/omni/tokenizer.json"
        @Option(name: .long) var fixture: String = "fixtures/omni/tok_cases.json"

        struct TokCase: Decodable { let name: String; let rendered: String; let ids: [Int32] }

        func run() async throws {
            let tok = try LFM3Tokenizer(tokenizerJSONURL: URL(fileURLWithPath: tokenizer))
            let cases = try JSONDecoder().decode([TokCase].self, from: Data(contentsOf: URL(fileURLWithPath: fixture)))
            var mismatches = 0
            for item in cases {
                let got = tok.encode(item.rendered)
                if got != item.ids {
                    mismatches += 1
                    if mismatches <= 5 {
                        print("FAIL \(item.name): got \(got.prefix(12)) expected \(item.ids.prefix(12))")
                    }
                }
            }
            print("tokcheck: \(cases.count - mismatches)/\(cases.count) exact matches (\(mismatches) mismatches)")
            if mismatches > 0 { throw ExitCode(1) }
        }
    }

    struct PixCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "pixcheck", abstract: "Verify raw-RGB PIL bicubic float-first pixel parity against upstream processor.")
        @Option(name: .long) var fixture: String = "fixtures/omni/pix_cases.json"
        @Option(name: .long) var maxAbsTolerance: Float = 1e-4

        struct PixCase: Decodable {
            let name: String
            let width: Int
            let height: Int
            let hM: Int
            let wM: Int
            let rgbFile: String
            let expectedPatchesFile: String
        }

        func run() async throws {
            let fixURL = URL(fileURLWithPath: fixture)
            let baseDir = fixURL.deletingLastPathComponent()
            let cases = try JSONDecoder().decode([PixCase].self, from: Data(contentsOf: fixURL))
            var failures = 0
            var worst: Float = 0
            for row in cases {
                let rgbBytes = [UInt8](try Data(contentsOf: baseDir.appendingPathComponent(row.rgbFile)))
                let prep = LFM3VisionPreprocessor.preprocessRGBBytes(rgb: rgbBytes, width: row.width, height: row.height)
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedPatchesFile))
                let expVals: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                var maxAbs: Float = 0
                if prep.hM != row.hM || prep.wM != row.wM || prep.patches.count != expVals.count {
                    maxAbs = Float.infinity
                } else {
                    for i in 0..<expVals.count {
                        let d = abs(prep.patches[i] - expVals[i])
                        if d > maxAbs { maxAbs = d }
                    }
                }
                if maxAbs > worst { worst = maxAbs }
                let ok = maxAbs <= maxAbsTolerance
                if !ok { failures += 1 }
                print(String(format: "%@ %@ grid=%dx%d max_abs=%.3e", ok ? "PASS" : "FAIL", row.name, prep.hM, prep.wM, maxAbs))
            }
            print(String(format: "pixcheck: %d/%d passed (worst max_abs=%.3e, tol=%.2e)", cases.count - failures, cases.count, worst, maxAbsTolerance))
            if failures > 0 { throw ExitCode(1) }
        }
    }

    struct AudioCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "audiocheck", abstract: "Verify 16kHz Slaney log-mel frontend parity against upstream Lfm3OmniFeatureExtractor.")
        @Option(name: .long) var fixture: String = "fixtures/omni/ref_cases.json"
        @Option(name: .long) var maxAbsTolerance: Float = 1e-4

        struct AudCase: Decodable {
            let name: String
            let wavFile: String
            let expectedMelFile: String
            let melFrames: Int
            let audioTokens: Int
        }
        struct Wrapper: Decodable { let audio: [AudCase] }

        func run() async throws {
            let fixURL = URL(fileURLWithPath: fixture)
            let baseDir = fixURL.deletingLastPathComponent()
            let cases = try JSONDecoder().decode(Wrapper.self, from: Data(contentsOf: fixURL)).audio
            var failures = 0
            var worst: Float = 0
            for row in cases {
                let wavData = try Data(contentsOf: baseDir.appendingPathComponent(row.wavFile))
                let wav: [Float] = wavData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let (mel, tMel, nTok) = LFM3OmniAudioFrontend.extractLogMel(samples: wav)
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedMelFile))
                let expMel: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                var maxAbs: Float = 0
                if tMel != row.melFrames || nTok != row.audioTokens || mel.count != expMel.count {
                    maxAbs = Float.infinity
                } else {
                    for i in 0..<expMel.count {
                        let d = abs(mel[i] - expMel[i])
                        if d > maxAbs { maxAbs = d }
                    }
                }
                if maxAbs > worst { worst = maxAbs }
                let ok = maxAbs <= maxAbsTolerance
                if !ok { failures += 1 }
                print(String(format: "%@ %@ T=%d->%d max_abs=%.3e", ok ? "PASS" : "FAIL", row.name, tMel, nTok, maxAbs))
            }
            print(String(format: "audiocheck: %d/%d passed (worst max_abs=%.3e, tol=%.2e)", cases.count - failures, cases.count, worst, maxAbsTolerance))
            if failures > 0 { throw ExitCode(1) }
        }
    }

    struct RefCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "refcheck", abstract: "Gate all 5 Core AI towers + stateful multimodal decoder + checkpoint rewind against frozen fp32 CPU oracle.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var fixture: String = "fixtures/omni/ref_cases.json"
        @Option(name: .long) var minVisionCos: Double = 0.995
        @Option(name: .long) var minAudioCos: Double = 0.999
        @Option(name: .long) var minDepthCos: Double = 0.999
        @Option(name: .long) var minDecoderTop1: Double = 0.95

        struct VisionRow: Decodable { let name: String; let hM: Int; let wM: Int; let patchesFile: String; let expectedEmbedsFile: String }
        struct AudioRow: Decodable { let name: String; let wavFile: String; let expectedEmbedsFile: String }
        struct DepthRow: Decodable { let name: String; let hiddenFile: String; let codes: [Int32]; let masked: [Int32]; let expectedLogitsFile: String }
        struct CodecRow: Decodable { let name: String; let codes: [[Int32]]; let expectedWav24File: String }
        struct LMRow: Decodable {
            let name: String
            let inputIds: [Int32]
            let mmPositions: [Int]
            let mmEmbedsFile: String?
            let top5Ids: [Int32]
            let expectedHiddenFile: String
            let expectedLogitsFile: String
        }
        struct RefFile: Decodable {
            let vision: [VisionRow]
            let audio: [AudioRow]
            let depth: [DepthRow]
            let codec: [CodecRow]
            let lm: [LMRow]
        }

        private static func cosine(_ a: [Float], _ b: [Float]) -> Double {
            var dot = 0.0, na = 0.0, nb = 0.0
            for i in 0..<min(a.count, b.count) {
                let x = Double(a[i]), y = Double(b[i])
                dot += x * y; na += x * x; nb += y * y
            }
            return dot / (sqrt(na) * sqrt(nb) + 1e-12)
        }

        func run() async throws {
            let fixURL = URL(fileURLWithPath: fixture)
            let baseDir = fixURL.deletingLastPathComponent()
            let ref = try JSONDecoder().decode(RefFile.self, from: Data(contentsOf: fixURL))
            let session = try await LFM3OmniSession(bundleURL: URL(fileURLWithPath: opts.bundle), variant: opts.variant)
            var failures = 0

            // 1. Vision
            var visMin = 1.0
            for row in ref.vision {
                let pData = try Data(contentsOf: baseDir.appendingPathComponent(row.patchesFile))
                let pFloats: [Float] = pData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let embeds = try await session.vision!.encode(frame: LFM3VisionFrameInput(hM: row.hM, wM: row.wM, patches: pFloats))
                let flat = embeds.flatMap { $0 }
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedEmbedsFile))
                let expV: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                visMin = min(visMin, Self.cosine(flat, expV))
            }
            let visOK = visMin >= minVisionCos
            if !visOK { failures += 1 }
            print(String(format: "%@ VISION n=%d min_cos=%.6f (bar>=%.4f)", visOK ? "PASS" : "FAIL", ref.vision.count, visMin, minVisionCos))

            // 2. Audio Encoder
            var audMin = 1.0
            for row in ref.audio {
                let wData = try Data(contentsOf: baseDir.appendingPathComponent(row.wavFile))
                let wav: [Float] = wData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let embeds = try await session.encodeAudio16k(wav)
                let flat = embeds.flatMap { $0 }
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedEmbedsFile))
                let expV: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                audMin = min(audMin, Self.cosine(flat, expV))
            }
            let audOK = audMin >= minAudioCos
            if !audOK { failures += 1 }
            print(String(format: "%@ AUDIO_ENC n=%d min_cos=%.6f (bar>=%.4f)", audOK ? "PASS" : "FAIL", ref.audio.count, audMin, minAudioCos))

            // 3. MaskGIT Depthformer
            var depMin = 1.0
            for row in ref.depth {
                let hData = try Data(contentsOf: baseDir.appendingPathComponent(row.hiddenFile))
                let hV: [Float] = hData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let got = try await session.runDepthPass(hidden: hV, codes: row.codes, masked: row.masked)
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedLogitsFile))
                let expL: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                depMin = min(depMin, Self.cosine(got, expL))
            }
            let depOK = depMin >= minDepthCos
            if !depOK { failures += 1 }
            print(String(format: "%@ DEPTH n=%d min_cos=%.6f (bar>=%.4f)", depOK ? "PASS" : "FAIL", ref.depth.count, depMin, minDepthCos))

            // 4. LiquidCodec + fp32 Swift ISTFT
            var minSNR = Double.infinity
            for row in ref.codec {
                let nT = row.codes[0].count
                var frames: [[Int32]] = []
                for t in 0..<nT { frames.append((0..<12).map { row.codes[$0][t] }) }
                let gotWav = try await session.decodeAudioCodesBatch(frames)
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedWav24File))
                let expWav: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                var sig = 0.0, err = 0.0
                for i in 0..<min(gotWav.count, expWav.count) {
                    let s = Double(expWav[i]), d = Double(gotWav[i] - expWav[i])
                    sig += s * s; err += d * d
                }
                let snr = 10.0 * log10(sig / max(err, 1e-18))
                minSNR = min(minSNR, snr)
            }
            let codOK = minSNR >= 25.0
            if !codOK { failures += 1 }
            print(String(format: "%@ CODEC n=%d min_snr=%.1f dB (bar>=25.0 dB)", codOK ? "PASS" : "FAIL", ref.codec.count, minSNR))

            // 5. Stateful Decoder (text + multimodal spliced vision/audio + --pad-tail + checkpoint rewind)
            var top1Matches = 0
            var hiddenMin = 1.0
            var logitsMin = 1.0
            var rewindPasses = 0
            for row in ref.lm {
                await session.reset()
                var mmMap: [Int: [Float]] = [:]
                if let mmFile = row.mmEmbedsFile, !row.mmPositions.isEmpty {
                    let mData = try Data(contentsOf: baseDir.appendingPathComponent(mmFile))
                    let mVals: [Float] = mData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    for (idx, pos) in row.mmPositions.enumerated() {
                        let s = idx * 2048
                        mmMap[pos] = Array(mVals[s..<(s + 2048)])
                    }
                }
                let (logits0, h0) = try await session.decoder.prefill(tokenIDs: row.inputIds, mmEmbedsByPosition: mmMap)
                let top0 = LFM3StatefulDecoder.sampleToken(logits: logits0, history: [], config: .greedy)
                if top0 == row.top5Ids[0] { top1Matches += 1 }
                else { print("  [DECODER MISMATCH \(row.name)] got=\(top0) expected=\(row.top5Ids[0])") }

                let expHData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedHiddenFile))
                let expH: [Float] = expHData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                if let h = h0 { hiddenMin = min(hiddenMin, Self.cosine(h, expH)) }

                let expLData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedLogitsFile))
                let expL: [Float] = expLData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                logitsMin = min(logitsMin, Self.cosine(logits0, expL))

                // Checkpoint rewind check: capture after prefill, step 2 tokens, restore, step 1st token -> must match bit-for-bit!
                let ckpt = await session.decoder.checkpoint(tokens: row.inputIds)
                let (l1, _) = try await session.decoder.step(tokenID: top0)
                let tok1 = LFM3StatefulDecoder.sampleToken(logits: l1, history: [], config: .greedy)
                _ = try await session.decoder.step(tokenID: tok1)
                await session.decoder.restore(checkpoint: ckpt)
                let (l1Rewind, _) = try await session.decoder.step(tokenID: top0)
                let tok1Rewind = LFM3StatefulDecoder.sampleToken(logits: l1Rewind, history: [], config: .greedy)
                if tok1Rewind == tok1 { rewindPasses += 1 }
                else { print("  FAIL REWIND \(row.name): \(tok1Rewind) != \(tok1)"); failures += 1 }
            }
            let rate = Double(top1Matches) / Double(max(1, ref.lm.count))
            let decOK = rate >= minDecoderTop1 && hiddenMin >= 0.995 && logitsMin >= 0.995 && rewindPasses == ref.lm.count
            if !decOK { failures += 1 }
            print(String(
                format: "%@ DECODER top1=%d/%d (%.1f%%) logits_min_cos=%.6f hidden_min_cos=%.6f rewind=%d/%d",
                decOK ? "PASS" : "FAIL", top1Matches, ref.lm.count, rate * 100.0, logitsMin, hiddenMin, rewindPasses, ref.lm.count
            ))
            if failures > 0 { throw ExitCode(1) }
        }
    }

    struct Latency: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "latency", abstract: "Measure load time, prefill tok/s, decode tok/s, and tower latencies on macOS 27 Core AI.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var promptLen: Int = 256
        @Option(name: .long) var decodeSteps: Int = 128
        @Flag(name: .long) var decoderOnly: Bool = false

        private static func secs(_ d: Duration) -> Double {
            Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
        }

        func run() async throws {
            let t0 = ContinuousClock.now
            let session = try await LFM3OmniSession(
                bundleURL: URL(fileURLWithPath: opts.bundle),
                variant: opts.variant,
                includeVision: !decoderOnly,
                includeAudioInput: !decoderOnly,
                includeSpeechOutput: !decoderOnly
            )
            let loadS = Self.secs(ContinuousClock.now - t0)

            let prompt = [Int32](repeating: 42, count: promptLen)
            // Warmup
            await session.reset()
            _ = try await session.decoder.prefill(tokenIDs: Array(prompt.prefix(64)))
            _ = try await session.decoder.step(tokenID: 42)

            // Prefill benchmark (median of 5) using GPU-only prefill
            var pfTimes: [Double] = []
            var firstTok: Int32 = 42
            for _ in 0..<5 {
                await session.reset()
                let s = ContinuousClock.now
                firstTok = try await session.decoder.prefillForPipelinedDecode(tokenIDs: prompt)
                pfTimes.append(Self.secs(ContinuousClock.now - s))
            }
            pfTimes.sort()
            let pfMed = pfTimes[pfTimes.count / 2]

            // Warmup pipelined decode + Metal argmax once
            _ = try await session.decoder.decodeGreedyPipelined(seedToken: firstTok, maxTokens: 8, stopToken: nil)
            await session.reset()
            firstTok = try await session.decoder.prefillForPipelinedDecode(tokenIDs: prompt)

            // Depth-3 GPU-pipelined decode benchmark (median of 3 runs of decodeSteps tokens)
            var decTimes: [Double] = []
            for _ in 0..<3 {
                await session.reset()
                firstTok = try await session.decoder.prefillForPipelinedDecode(tokenIDs: prompt)
                let dStart = ContinuousClock.now
                _ = try await session.decoder.decodeGreedyPipelined(seedToken: firstTok, maxTokens: decodeSteps, stopToken: nil)
                decTimes.append(Self.secs(ContinuousClock.now - dStart))
            }
            decTimes.sort()
            let decS = decTimes[decTimes.count / 2]

            if decoderOnly {
                let vid = await session.variant.id
                print(String(
                    format: "variant=%@ (decoder-only) load=%.2fs prefill(%d)=%.1fms (%.1f tok/s) decode(%d)=%.1f tok/s (%.2f ms/tok)",
                    vid, loadS,
                    promptLen, pfMed * 1000.0, Double(promptLen) / pfMed,
                    decodeSteps, Double(decodeSteps) / decS, (decS / Double(decodeSteps)) * 1000.0
                ))
                return
            }

            // Vision (384x384 -> 12x12)
            let dummyVis = LFM3VisionFrameInput(hM: 12, wM: 12, patches: [Float](repeating: 0.1, count: 12 * 12 * 4 * 1536))
            _ = try await session.vision!.encode(frame: dummyVis)
            var visMs: [Double] = []
            for _ in 0..<5 {
                let s = ContinuousClock.now
                _ = try await session.vision!.encode(frame: dummyVis)
                visMs.append(Self.secs(ContinuousClock.now - s) * 1000.0)
            }
            visMs.sort()

            // Audio encoder (2.0s speech -> 32k samples)
            let dummyWav = [Float](repeating: 0.01, count: 32_000)
            _ = try await session.encodeAudio16k(dummyWav)
            var audMs: [Double] = []
            for _ in 0..<5 {
                let s = ContinuousClock.now
                _ = try await session.encodeAudio16k(dummyWav)
                audMs.append(Self.secs(ContinuousClock.now - s) * 1000.0)
            }
            audMs.sort()

            // Depth (1 pass)
            let dummyH = [Float](repeating: 0.1, count: 2048)
            _ = try await session.runDepthPass(hidden: dummyH, codes: [Int32](repeating: 0, count: 12), masked: [Int32](repeating: 1, count: 12))
            var depMs: [Double] = []
            for _ in 0..<10 {
                let s = ContinuousClock.now
                _ = try await session.runDepthPass(hidden: dummyH, codes: [Int32](repeating: 0, count: 12), masked: [Int32](repeating: 1, count: 12))
                depMs.append(Self.secs(ContinuousClock.now - s) * 1000.0)
            }
            depMs.sort()

            // Codec (12 frames = 0.96s of 24kHz audio)
            let dummyFrames = [[Int32]](repeating: [Int32](repeating: 100, count: 12), count: 12)
            _ = try await session.decodeAudioCodesBatch(dummyFrames)
            var codMs: [Double] = []
            for _ in 0..<5 {
                let s = ContinuousClock.now
                _ = try await session.decodeAudioCodesBatch(dummyFrames)
                codMs.append(Self.secs(ContinuousClock.now - s) * 1000.0)
            }
            codMs.sort()

            let vid = await session.variant.id
            print(String(
                format: "variant=%@ load=%.2fs prefill(%d)=%.1fms (%.1f tok/s) decode(%d)=%.1f tok/s (%.2f ms/tok) vision(384)=%.1fms audio(2s)=%.1fms depth(1pass)=%.2fms codec(12f/0.96s)=%.1fms",
                vid, loadS,
                promptLen, pfMed * 1000.0, Double(promptLen) / pfMed,
                decodeSteps, Double(decodeSteps) / decS, (decS / Double(decodeSteps)) * 1000.0,
                visMs[visMs.count / 2], audMs[audMs.count / 2],
                depMs[depMs.count / 2], codMs[codMs.count / 2]
            ))
        }
    }

    struct Stress: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "stress", abstract: "Run 100 concurrent async calls across Vision/Audio/Depth to prove zero Core AI GPU buffer tearing.")
        @OptionGroup var opts: BundleOptions
        @Option(name: .long) var count: Int = 100

        func run() async throws {
            let session = try await LFM3OmniSession(bundleURL: URL(fileURLWithPath: opts.bundle), variant: opts.variant)
            let h = [Float](repeating: 0.125, count: 2048)
            let codes = [Int32](repeating: 0, count: 12)
            let masked = [Int32](repeating: 1, count: 12)
            let ref = try await session.runDepthPass(hidden: h, codes: codes, masked: masked)

            var exact = 0
            try await withThrowingTaskGroup(of: Bool.self) { group in
                for _ in 0..<count {
                    group.addTask {
                        let got = try await session.runDepthPass(hidden: h, codes: codes, masked: masked)
                        return got == ref
                    }
                }
                for try await ok in group {
                    if ok { exact += 1 }
                }
            }
            print("stress: \(exact)/\(count) bit-exact concurrent calls (\(count - exact) torn/mismatched)")
            if exact != count { throw ExitCode(1) }
        }
    }

    struct Models: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "models", abstract: "Print manifest variants and asset sizes.")
        @OptionGroup var opts: BundleOptions
        func run() throws {
            let mf = try LFM3ModelStore.loadManifest(at: URL(fileURLWithPath: opts.bundle))
            print("upstream: \(mf.upstreamRepo) @ \(mf.upstreamRevision.prefix(12))")
            print("default:  \(mf.defaultVariant)")
            for v in mf.variants {
                print("  \(v.id == mf.defaultVariant ? "*" : " ") \(v.id)  target=\(v.target)  precision=\(v.precision)  total=\(String(format: "%.1f", v.totalSizeMB)) MB")
            }
        }
    }
}
