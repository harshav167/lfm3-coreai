import ArgumentParser
import Foundation
import LFM3Core
import LFM3VL

@main
struct LFM3VLCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "lfm3-vl",
        abstract: "macOS 27+ Apple Core AI CLI and verification harness for LiquidAI/LFM3-VL-2B.",
        subcommands: [Chat.self, RefCheck.self, Latency.self, Models.self],
        defaultSubcommand: Chat.self
    )
}

struct VLBundleOptions: ParsableArguments {
    @Option(name: .long) var bundle: String = "artifacts/vl"
    @Option(name: .long) var variant: String?
}

extension LFM3VLCLI {
    struct Chat: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "chat", abstract: "Run text or image VQA with optional <think> reasoning.")
        @OptionGroup var opts: VLBundleOptions
        @Option(name: .long) var system: String?
        @Option(name: .long) var prompt: String = "Describe what you see in detail."
        @Option(name: .long) var image: String?
        @Flag(name: .long) var noThink: Bool = false
        @Option(name: .long) var maxTokens: Int = 256

        func run() async throws {
            let session = try await LFM3VLSession(bundleURL: URL(fileURLWithPath: opts.bundle), variant: opts.variant)
            var inputs: [LFM3VLInput] = []
            if let img = image {
                inputs.append(.image(try LFM3VisionPreprocessor.loadCGImage(at: URL(fileURLWithPath: img))))
            }
            inputs.append(.text(prompt))
            let ans = try await session.respond(
                system: system,
                inputs: inputs,
                thinking: !noThink,
                sampling: LFM3SamplingConfig(temperature: 0.0, topP: 1.0, topK: 1, minP: 0.0, repetitionPenalty: 1.0, maxTokens: maxTokens),
                onReasoning: { chunk in FileHandle.standardError.write(Data(chunk.utf8)) },
                onReply: { chunk in FileHandle.standardOutput.write(Data(chunk.utf8)) }
            )
            print("")
            fputs(String(format: "[stats] prompt=%d completion=%d ttft=%.3fs decode=%.1f tok/s stop=%@\n",
                         ans.promptTokens, ans.completionTokens, ans.timeToFirstTokenSeconds, ans.tokensPerSecond, ans.stopReason.rawValue), stderr)
        }
    }

    struct RefCheck: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "refcheck", abstract: "Gate LFM3-VL Vision + Stateful Decoder against frozen fp32 CPU oracle.")
        @OptionGroup var opts: VLBundleOptions
        @Option(name: .long) var fixture: String = "fixtures/vl/ref_cases.json"
        @Option(name: .long) var minVisionCos: Double = 0.995
        @Option(name: .long) var minDecoderTop1: Double = 0.90

        struct VisionRow: Decodable { let name: String; let hM: Int; let wM: Int; let patchesFile: String; let expectedEmbedsFile: String }
        struct DecoderRow: Decodable { let name: String; let promptIds: [Int32]; let greedyIds: [Int32]; let firstLogitsTop1: Int32 }
        struct RefFile: Decodable { let vision: [VisionRow]; let decoder: [DecoderRow] }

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
            let session = try await LFM3VLSession(bundleURL: URL(fileURLWithPath: opts.bundle), variant: opts.variant)
            var failures = 0

            var visMin = 1.0
            for row in ref.vision {
                let pData = try Data(contentsOf: baseDir.appendingPathComponent(row.patchesFile))
                let pFloats: [Float] = pData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let embeds = try await session.vision.encode(frame: LFM3VisionFrameInput(hM: row.hM, wM: row.wM, patches: pFloats))
                let flat = embeds.flatMap { $0 }
                let expData = try Data(contentsOf: baseDir.appendingPathComponent(row.expectedEmbedsFile))
                let expV: [Float] = expData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                visMin = min(visMin, Self.cosine(flat, expV))
            }
            let visOK = visMin >= minVisionCos
            if !visOK { failures += 1 }
            print(String(format: "%@ VL_VISION n=%d min_cos=%.6f", visOK ? "PASS" : "FAIL", ref.vision.count, visMin))

            var pTop1 = 0
            for row in ref.decoder {
                await session.reset()
                let (logits, _) = try await session.decoder.prefill(tokenIDs: row.promptIds)
                let top0 = LFM3StatefulDecoder.sampleToken(logits: logits, history: [], config: .greedy)
                if top0 == row.firstLogitsTop1 { pTop1 += 1 }
                else { print("  [VL MISMATCH \(row.name)] got=\(top0) expected=\(row.firstLogitsTop1)") }
            }
            let rate = Double(pTop1) / Double(max(1, ref.decoder.count))
            let decOK = rate >= minDecoderTop1
            if !decOK { failures += 1 }
            print(String(format: "%@ VL_DECODER prompt_top1=%d/%d (%.1f%%)",
                         decOK ? "PASS" : "FAIL", pTop1, ref.decoder.count, rate * 100.0))
            if failures > 0 { throw ExitCode(1) }
        }
    }

    struct Latency: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "latency", abstract: "Measure LFM3-VL load, prefill tok/s, decode tok/s, and Vision latency.")
        @OptionGroup var opts: VLBundleOptions
        @Option(name: .long) var promptLen: Int = 256
        @Option(name: .long) var decodeSteps: Int = 64

        private static func secs(_ d: Duration) -> Double {
            Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
        }

        func run() async throws {
            let t0 = ContinuousClock.now
            let session = try await LFM3VLSession(bundleURL: URL(fileURLWithPath: opts.bundle), variant: opts.variant)
            let loadS = Self.secs(ContinuousClock.now - t0)
            let prompt = [Int32](repeating: 42, count: promptLen)
            await session.reset()
            _ = try await session.decoder.prefill(tokenIDs: Array(prompt.prefix(64)))
            _ = try await session.decoder.step(tokenID: 42)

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

            _ = try await session.decoder.decodeGreedyPipelined(seedToken: firstTok, maxTokens: 8, stopToken: nil)
            var decTimes: [Double] = []
            for _ in 0..<3 {
                await session.reset()
                firstTok = try await session.decoder.prefillForPipelinedDecode(tokenIDs: prompt)
                let d0 = ContinuousClock.now
                _ = try await session.decoder.decodeGreedyPipelined(seedToken: firstTok, maxTokens: decodeSteps, stopToken: nil)
                decTimes.append(Self.secs(ContinuousClock.now - d0))
            }
            decTimes.sort()
            let decS = decTimes[decTimes.count / 2]

            let dummyVis = LFM3VisionFrameInput(hM: 12, wM: 12, patches: [Float](repeating: 0.1, count: 12 * 12 * 4 * 1536))
            _ = try await session.vision.encode(frame: dummyVis)
            var visMs: [Double] = []
            for _ in 0..<5 {
                let s = ContinuousClock.now
                _ = try await session.vision.encode(frame: dummyVis)
                visMs.append(Self.secs(ContinuousClock.now - s) * 1000.0)
            }
            visMs.sort()

            let vid = await session.variant.id
            print(String(
                format: "variant=%@ load=%.2fs prefill(%d)=%.1fms (%.1f tok/s) decode(%d)=%.1f tok/s (%.2f ms/tok) vision(384)=%.1fms",
                vid, loadS,
                promptLen, pfMed * 1000.0, Double(promptLen) / pfMed,
                decodeSteps, Double(decodeSteps) / decS, (decS / Double(decodeSteps)) * 1000.0,
                visMs[visMs.count / 2]
            ))
        }
    }

    struct Models: AsyncParsableCommand {
        static let configuration = CommandConfiguration(commandName: "models", abstract: "Print LFM3-VL manifest variants.")
        @OptionGroup var opts: VLBundleOptions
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
