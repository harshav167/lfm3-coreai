import CoreGraphics
import Foundation
import LFM3Core

public enum LFM3VLStopReason: String, Sendable, Codable {
    case endOfTurn
    case maxTokens
    case cancelled
}

public struct LFM3VLPlacement: Sendable, Codable {
    public var visionEncoder: LFM3ComputeUnit
    public var decoder: LFM3ComputeUnit

    public init(visionEncoder: LFM3ComputeUnit = .gpu, decoder: LFM3ComputeUnit = .gpu) {
        self.visionEncoder = visionEncoder
        self.decoder = decoder
    }

    public static let gpuOnly = LFM3VLPlacement()
}

public enum LFM3VLInput: Sendable {
    case text(String)
    case image(CGImage, maxPixels: Int = 2_097_152)
}

public struct LFM3VLAnswer: Sendable {
    public let reply: String
    public let reasoning: String?
    public let promptTokens: Int
    public let completionTokens: Int
    public let timeToFirstTokenSeconds: Double
    public let tokensPerSecond: Double
    public let stopReason: LFM3VLStopReason
}

/// Thin macOS 27+ Apple Core AI runtime for `LiquidAI/LFM3-VL-2B` built directly on `LFM3Core`.
public actor LFM3VLSession {
    public let manifest: LFM3Manifest
    public let variant: LFM3VariantSpec
    public let tokenizer: LFM3Tokenizer
    public let decoder: LFM3StatefulDecoder
    public let vision: LFM3VisionRunner

    public init(
        bundleURL: URL,
        variant variantID: String? = nil,
        placement: LFM3VLPlacement = .gpuOnly,
        maxContextTokens: Int = 32_768
    ) async throws {
        let mf = try LFM3ModelStore.loadManifest(at: bundleURL)
        guard let spec = mf.variant(id: variantID), let vRel = spec.visionAsset else {
            throw NSError(domain: "LFM3VLSession", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid VL variant"])
        }
        self.manifest = mf
        self.variant = spec
        self.tokenizer = try LFM3Tokenizer(tokenizerJSONURL: bundleURL.appendingPathComponent("tokenizer.json"))
        self.decoder = try await LFM3StatefulDecoder(
            aimodelURL: bundleURL.appendingPathComponent(spec.decoderAsset),
            computeUnit: placement.decoder,
            emitHidden: false,
            maxContextTokens: maxContextTokens
        )
        self.vision = try await LFM3VisionRunner(
            aimodelURL: bundleURL.appendingPathComponent(vRel),
            computeUnit: placement.visionEncoder
        )
    }

    public func reset() async {
        await decoder.reset()
    }

    public func respond(
        system: String? = nil,
        inputs: [LFM3VLInput],
        thinking: Bool = true,
        sampling: LFM3SamplingConfig = .greedy,
        onReasoning: (@Sendable (String) -> Void)? = nil,
        onReply: (@Sendable (String) -> Void)? = nil
    ) async throws -> LFM3VLAnswer {
        let tStart = ContinuousClock.now
        await reset()

        var userContent = ""
        var mmQueue: [[[Float]]] = []
        for item in inputs {
            switch item {
            case .text(let s):
                userContent += s
            case .image(let cg, let maxPx):
                let prep = try LFM3VisionPreprocessor.preprocessImage(cg, maxPixels: maxPx)
                let embeds = try await vision.encode(frame: prep)
                userContent += "<|vision_start|><|image|><|vision_end|>"
                mmQueue.append(embeds)
            }
        }

        var msgs: [LFM3ChatTemplate.Message] = []
        if let sys = system, !sys.isEmpty { msgs.append(.init(role: "system", content: sys)) }
        msgs.append(.init(role: "user", content: userContent))
        let rendered = LFM3ChatTemplate.render(messages: msgs, enableThinking: thinking, addGenerationPrompt: true)
        let rawIDs = tokenizer.encode(rendered)

        var expandedIDs: [Int32] = []
        var mmMap: [Int: [Float]] = [:]
        var imgIdx = 0
        for id in rawIDs {
            if id == LFM3Tokenizer.imageTokenID && imgIdx < mmQueue.count {
                for vec in mmQueue[imgIdx] {
                    mmMap[expandedIDs.count] = vec
                    expandedIDs.append(id)
                }
                imgIdx += 1
            } else {
                expandedIDs.append(id)
            }
        }

        var (logits, _) = try await decoder.prefill(tokenIDs: expandedIDs, mmEmbedsByPosition: mmMap)
        let tFirst = ContinuousClock.now
        let ttftDur = tFirst - tStart
        let ttft = Double(ttftDur.components.seconds) + Double(ttftDur.components.attoseconds) / 1e18

        var inThink = thinking // rendered prompt opens `<think>` when thinking == true
        var reasoningIDs: [Int32] = []
        var replyIDs: [Int32] = []
        var allGen: [Int32] = []
        var stopReason: LFM3VLStopReason = .maxTokens

        func routeToken(_ tok: Int32) {
            if inThink {
                if tok == LFM3Tokenizer.thinkCloseID {
                    inThink = false
                } else {
                    reasoningIDs.append(tok)
                    let piece = tokenizer.decode([tok], skipSpecialTokens: true)
                    if !piece.isEmpty { onReasoning?(piece) }
                }
            } else {
                replyIDs.append(tok)
                let piece = tokenizer.decode([tok], skipSpecialTokens: true)
                if !piece.isEmpty { onReply?(piece) }
            }
        }

        if sampling.temperature <= 0.0 && sampling.repetitionPenalty == 1.0 {
            let first = LFM3StatefulDecoder.sampleToken(logits: logits, history: [], config: .greedy)
            if first == LFM3Tokenizer.eosID {
                stopReason = .endOfTurn
            } else {
                allGen.append(first)
                routeToken(first)
                if sampling.maxTokens > 1 {
                    let more = try await decoder.decodeGreedyPipelined(
                        seedToken: first,
                        maxTokens: sampling.maxTokens - 1,
                        stopToken: LFM3Tokenizer.eosID
                    )
                    for tok in more {
                        allGen.append(tok)
                        routeToken(tok)
                    }
                    if allGen.count < sampling.maxTokens { stopReason = .endOfTurn }
                }
            }
        } else {
            for _ in 0..<sampling.maxTokens {
                let next = LFM3StatefulDecoder.sampleToken(logits: logits, history: allGen, config: sampling)
                if next == LFM3Tokenizer.eosID { stopReason = .endOfTurn; break }
                allGen.append(next)
                routeToken(next)
                (logits, _) = try await decoder.step(tokenID: next)
            }
        }

        let decodeDur = ContinuousClock.now - tFirst
        let decodeSecs = max(Double(decodeDur.components.seconds) + Double(decodeDur.components.attoseconds) / 1e18, 1e-6)
        let tps = allGen.count > 1 ? Double(allGen.count - 1) / decodeSecs : 0.0

        let rawReply = tokenizer.decode(replyIDs, skipSpecialTokens: true)
        let trimmedReply = thinking ? rawReply.replacingOccurrences(of: "^\\s+", with: "", options: .regularExpression) : rawReply
        let reasoningText = reasoningIDs.isEmpty ? nil : tokenizer.decode(reasoningIDs, skipSpecialTokens: true)

        return LFM3VLAnswer(
            reply: trimmedReply,
            reasoning: reasoningText,
            promptTokens: expandedIDs.count,
            completionTokens: allGen.count,
            timeToFirstTokenSeconds: ttft,
            tokensPerSecond: tps,
            stopReason: stopReason
        )
    }
}
