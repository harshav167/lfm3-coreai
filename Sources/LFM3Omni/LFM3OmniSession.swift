import CoreAI
import CoreGraphics
import Foundation
import LFM3Core

public enum LFM3GenerationMode: String, Sendable, Codable {
    case text
    case audio
    case interleaved
}

public enum LFM3OmniStopReason: String, Sendable, Codable {
    case endOfTurn
    case audioEOS
    case maxTokens
    case cancelled
}

public struct LFM3OmniPlacement: Sendable, Codable {
    public var decoder: LFM3ComputeUnit
    public var visionEncoder: LFM3ComputeUnit
    public var audioEncoder: LFM3ComputeUnit
    public var depthDecoder: LFM3ComputeUnit
    public var audioCodec: LFM3ComputeUnit

    public init(
        decoder: LFM3ComputeUnit = .gpu,
        visionEncoder: LFM3ComputeUnit = .gpu,
        audioEncoder: LFM3ComputeUnit = .gpu,
        depthDecoder: LFM3ComputeUnit = .gpu,
        audioCodec: LFM3ComputeUnit = .gpu
    ) {
        self.decoder = decoder
        self.visionEncoder = visionEncoder
        self.audioEncoder = audioEncoder
        self.depthDecoder = depthDecoder
        self.audioCodec = audioCodec
    }

    public static let gpuOnly = LFM3OmniPlacement()
}

public enum LFM3OmniPart: Sendable {
    case text(String)
    case image(CGImage, maxPixels: Int = 2_097_152)
    case audioSamples16k([Float])
    case audioFile(URL)
}

public struct LFM3OmniResponse: Sendable {
    public let text: String
    public let audioSamples24k: [Float]?
    public let promptTokens: Int
    public let completionTokens: Int
    public let audioFrames: Int
    public let timeToFirstTokenSeconds: Double
    public let timeToFirstAudioSeconds: Double?
    public let stopReason: LFM3OmniStopReason
}

/// Complete macOS 27+ Apple Core AI runtime for `LiquidAI/LFM3-Omni-2B`.
public actor LFM3OmniSession {
    public static let numCodebooks = 12
    public static let codebookSize = 2017
    public static let audioEOSCode: Int32 = 2016
    public static let interleavedNText = 6
    public static let interleavedNAudio = 12

    public let manifest: LFM3Manifest
    public let variant: LFM3VariantSpec
    public let tokenizer: LFM3Tokenizer
    public let decoder: LFM3StatefulDecoder
    public let vision: LFM3VisionRunner?

    private let audioModel: AIModel?
    private let audioFn: InferenceFunction?
    private let audioMutex = AsyncMutex()

    private let depthModel: AIModel?
    private let depthFn: InferenceFunction?
    private let depthMutex = AsyncMutex()

    private let codecModel: AIModel?
    private let codecStepFn: InferenceFunction?
    private let codecBatchFn: InferenceFunction?
    private let codecMutex = AsyncMutex()
    private let synth: LiquidCodecSynth?
    private let codebookEmbedTable: [Float16]? // [12 * 2017 * 2048]

    private var codecK: NDArray?
    private var codecV: NDArray?
    private var codecConv: NDArray?
    private var codecSteps: Int = 0

    public init(
        bundleURL: URL,
        variant variantID: String? = nil,
        placement: LFM3OmniPlacement = .gpuOnly,
        maxContextTokens: Int = 32_768,
        includeVision: Bool = true,
        includeAudioInput: Bool = true,
        includeSpeechOutput: Bool = true
    ) async throws {
        let mf = try LFM3ModelStore.loadManifest(at: bundleURL)
        guard let spec = mf.variant(id: variantID) else {
            throw NSError(domain: "LFM3OmniSession", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unknown variant"])
        }
        self.manifest = mf
        self.variant = spec
        self.tokenizer = try LFM3Tokenizer(tokenizerJSONURL: bundleURL.appendingPathComponent("tokenizer.json"))
        self.decoder = try await LFM3StatefulDecoder(
            aimodelURL: bundleURL.appendingPathComponent(spec.decoderAsset),
            computeUnit: placement.decoder,
            emitHidden: true,
            maxContextTokens: maxContextTokens
        )

        if includeVision, let vRel = spec.visionAsset {
            self.vision = try await LFM3VisionRunner(
                aimodelURL: bundleURL.appendingPathComponent(vRel),
                computeUnit: placement.visionEncoder
            )
        } else {
            self.vision = nil
        }

        if includeAudioInput, let aRel = spec.audioEncoderAsset {
            let (m, fns) = try await loadCoreAIModelAndFunctions(
                at: bundleURL.appendingPathComponent(aRel),
                options: placement.audioEncoder.specializationOptions(expectFrequentReshapes: true),
                functionNames: ["main"]
            )
            self.audioModel = m
            self.audioFn = fns["main"]
        } else {
            self.audioModel = nil; self.audioFn = nil
        }

        if includeSpeechOutput, let dRel = spec.depthAsset, let cRel = spec.codecAsset {
            let (dm, dfns) = try await loadCoreAIModelAndFunctions(
                at: bundleURL.appendingPathComponent(dRel),
                options: placement.depthDecoder.specializationOptions(expectFrequentReshapes: false),
                functionNames: ["main"]
            )
            let (cm, cfns) = try await loadCoreAIModelAndFunctions(
                at: bundleURL.appendingPathComponent(cRel),
                options: placement.audioCodec.specializationOptions(expectFrequentReshapes: true),
                functionNames: ["main", "batch"]
            )
            self.depthModel = dm; self.depthFn = dfns["main"]
            self.codecModel = cm; self.codecStepFn = cfns["main"]; self.codecBatchFn = cfns["batch"]
            self.synth = try LiquidCodecSynth(windowURL: bundleURL.appendingPathComponent("istft_window.f32"))
            let cbData = try Data(contentsOf: bundleURL.appendingPathComponent("codebook_embed.f16"))
            self.codebookEmbedTable = cbData.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        } else {
            self.depthModel = nil; self.depthFn = nil
            self.codecModel = nil; self.codecStepFn = nil; self.codecBatchFn = nil
            self.synth = nil; self.codebookEmbedTable = nil
        }
    }

    public func reset() async {
        await decoder.reset()
        resetCodecState()
    }

    private func resetCodecState() {
        synth?.resetStream()
        codecSteps = 0
        codecK = NDArray(scalars: [Float16](repeating: 0, count: 3 * 1 * 2 * 256 * 64), shape: [3, 1, 2, 256, 64])
        codecV = NDArray(scalars: [Float16](repeating: 0, count: 3 * 1 * 2 * 256 * 64), shape: [3, 1, 2, 256, 64])
        codecConv = NDArray(scalars: [Float16](repeating: 0, count: 5 * 1 * 512 * 6), shape: [5, 1, 512, 6])
    }

    public func encodeAudio16k(_ samples: [Float]) async throws -> [[Float]] {
        guard let afn = audioFn else {
            throw NSError(domain: "LFM3OmniSession", code: 2, userInfo: [NSLocalizedDescriptionKey: "Audio encoder not loaded"])
        }
        let (mel, nFrames, nTokens) = LFM3OmniAudioFrontend.extractLogMel(samples: samples)
        let padT = max(16, ((nFrames + 7) / 8) * 8)
        var mel16 = [Float16](repeating: 0, count: 128 * padT)
        for m in 0..<128 {
            for t in 0..<nFrames {
                mel16[m * padT + t] = Float16(mel[m * nFrames + t])
            }
        }
        let melConst = mel16
        return try await audioMutex.withLock {
            var out = try await afn.run(inputs: ["input_features": NDArray(scalars: melConst, shape: [1, 128, padT])])
            guard let arr = out.remove("audio_embeds")?.ndArray else {
                throw NSError(domain: "LFM3OmniSession", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing audio_embeds"])
            }
            let flat = LFM3StatefulDecoder.readFloatArray(from: arr)
            var rows: [[Float]] = []
            rows.reserveCapacity(nTokens)
            for i in 0..<nTokens {
                let s = i * 2048
                rows.append(Array(flat[s..<(s + 2048)]))
            }
            return rows
        }
    }

    /// Run a single pass of `depth.aimodel` -> `[12 * 2017]` float logits.
    public func runDepthPass(hidden: [Float], codes: [Int32], masked: [Int32]) async throws -> [Float] {
        guard let dfn = depthFn else {
            throw NSError(domain: "LFM3OmniSession", code: 4, userInfo: [NSLocalizedDescriptionKey: "Depth decoder not loaded"])
        }
        let h16 = hidden.map(Float16.init)
        return try await depthMutex.withLock {
            var out = try await dfn.run(inputs: [
                "hidden_state": NDArray(scalars: h16, shape: [1, 2048]),
                "codes": NDArray(scalars: codes, shape: [1, 12]),
                "masked": NDArray(scalars: masked, shape: [1, 12]),
            ])
            guard let arr = out.remove("logits")?.ndArray else {
                throw NSError(domain: "LFM3OmniSession", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing depth logits"])
            }
            return LFM3StatefulDecoder.readFloatArray(from: arr)
        }
    }

    /// 3-pass `[4, 4, 4]` MaskGIT speech-frame sampler matching `modeling_lfm3_omni.py:1074-1095`.
    private func sampleAudioFrame(
        hidden: [Float],
        history: [[Int32]],
        temperature: Float,
        topK: Int,
        repetitionPenalty: Float
    ) async throws -> [Int32] {
        var codes = [Int32](repeating: 0, count: 12)
        var masked = [Int32](repeating: 1, count: 12)
        let order = (0..<12).shuffled()
        let schedule = [4, 4, 4]
        var cursor = 0
        for take in schedule {
            let logitsAll = try await runDepthPass(hidden: hidden, codes: codes, masked: masked)
            let pick = Array(order[cursor..<(cursor + take)])
            cursor += take
            for cb in pick {
                let base = cb * Self.codebookSize
                let slice = Array(logitsAll[base..<(base + Self.codebookSize)])
                let cbHist = history.map { $0[cb] }
                let cfg = LFM3SamplingConfig(
                    temperature: temperature, topP: 1.0, topK: topK, minP: 0.0,
                    repetitionPenalty: repetitionPenalty, maxTokens: 1
                )
                codes[cb] = LFM3StatefulDecoder.sampleToken(logits: slice, history: cbHist, config: cfg)
                masked[cb] = 0
            }
        }
        return codes
    }

    private func embedAudioFrame(_ codes: [Int32]) throws -> [Float] {
        guard let table = codebookEmbedTable else {
            throw NSError(domain: "LFM3OmniSession", code: 6, userInfo: [NSLocalizedDescriptionKey: "Missing codebook_embed.f16"])
        }
        var sum = [Float](repeating: 0, count: 2048)
        for cb in 0..<12 {
            let row = (cb * Self.codebookSize + Int(codes[cb])) * 2048
            for j in 0..<2048 { sum[j] += Float(table[row + j]) }
        }
        return sum
    }

    /// Decode a batch of generated speech frames `[[Int32]]` (`[nFrames][12]`) to 24 kHz mono PCM.
    public func decodeAudioCodesBatch(_ frames: [[Int32]]) async throws -> [Float] {
        guard let cfn = codecBatchFn, let syn = synth, !frames.isEmpty else { return [] }
        let t = frames.count
        var flat = [Int32](repeating: 0, count: 12 * t)
        for f in 0..<t {
            for cb in 0..<12 { flat[cb * t + f] = frames[f][cb] }
        }
        // Core AI `batch` requires T >= 2; duplicate + trim for 1-frame edge case
        let runT = max(2, t)
        var padded = flat
        if t == 1 {
            padded = [Int32](repeating: 0, count: 12 * 2)
            for cb in 0..<12 { padded[cb * 2] = frames[0][cb]; padded[cb * 2 + 1] = frames[0][cb] }
        }
        let codesConst = padded
        let (lm, ang) = try await codecMutex.withLock {
            var out = try await cfn.run(inputs: ["audio_codes": NDArray(scalars: codesConst, shape: [1, 12, runT])])
            let lmArr = out.remove("log_mag")!.ndArray!
            let angArr = out.remove("angle")!.ndArray!
            return (LFM3StatefulDecoder.readFloatArray(from: lmArr), LFM3StatefulDecoder.readFloatArray(from: angArr))
        }
        let wav = syn.synthesizeBatch(logMag: lm, angle: ang, nFrames: runT * 6)
        return t == 1 ? Array(wav.prefix(1920)) : wav
    }

    /// Run end-to-end multimodal inference (`"text"`, `"audio"`, or `"interleaved"`).
    public func respond(
        system: String? = nil,
        parts: [LFM3OmniPart],
        mode: LFM3GenerationMode = .text,
        temperature: Float = 0.0,
        audioTemperature: Float = 0.4,
        audioTopK: Int = 50,
        audioRepetitionPenalty: Float = 1.2,
        maxTokens: Int = 512,
        onText: (@Sendable (String) -> Void)? = nil,
        onAudio24k: (@Sendable ([Float]) -> Void)? = nil
    ) async throws -> LFM3OmniResponse {
        let tStart = ContinuousClock.now
        await reset()

        // 1. Encode media parts and assemble ChatML prompt + spliced mm embeddings
        var userContent = ""
        var mmQueue: [(tokenID: Int32, embeds: [[Float]])] = []
        for part in parts {
            switch part {
            case .text(let s):
                userContent += s
            case .image(let cg, let maxPx):
                guard let vis = vision else {
                    throw NSError(domain: "LFM3OmniSession", code: 7, userInfo: [NSLocalizedDescriptionKey: "Vision encoder not loaded"])
                }
                let prep = try LFM3VisionPreprocessor.preprocessImage(cg, maxPixels: maxPx)
                let embeds = try await vis.encode(frame: prep)
                userContent += "<|vision_start|><|image|><|vision_end|>"
                mmQueue.append((LFM3Tokenizer.imageTokenID, embeds))
            case .audioSamples16k(let wav):
                let embeds = try await encodeAudio16k(wav)
                userContent += "<|vision_start|><|audio|><|vision_end|>"
                mmQueue.append((LFM3Tokenizer.audioTokenID, embeds))
            case .audioFile(let url):
                let wav = try LFM3OmniAudioFrontend.loadMono16k(url: url)
                let embeds = try await encodeAudio16k(wav)
                userContent += "<|vision_start|><|audio|><|vision_end|>"
                mmQueue.append((LFM3Tokenizer.audioTokenID, embeds))
            }
        }

        var msgs: [LFM3ChatTemplate.Message] = []
        if let sys = system, !sys.isEmpty { msgs.append(.init(role: "system", content: sys)) }
        msgs.append(.init(role: "user", content: userContent))
        let rendered = LFM3ChatTemplate.render(messages: msgs, enableThinking: false, addGenerationPrompt: true)
        let rawIDs = tokenizer.encode(rendered)

        // Expand placeholder tokens and record exact mm_embeds positions
        var expandedIDs: [Int32] = []
        var mmMap: [Int: [Float]] = [:]
        var qIdx = 0
        for id in rawIDs {
            if qIdx < mmQueue.count && id == mmQueue[qIdx].tokenID {
                let embeds = mmQueue[qIdx].embeds
                qIdx += 1
                for vec in embeds {
                    mmMap[expandedIDs.count] = vec
                    expandedIDs.append(id)
                }
            } else {
                expandedIDs.append(id)
            }
        }

        if mode == .audio {
            expandedIDs.append(LFM3Tokenizer.audioStartID)
        } else if mode == .interleaved {
            expandedIDs.append(LFM3Tokenizer.mixedStartID)
        }

        let promptCount = expandedIDs.count
        var (logits, hiddenOpt) = try await decoder.prefill(tokenIDs: expandedIDs, mmEmbedsByPosition: mmMap)
        let ttftDur = ContinuousClock.now - tStart
        let ttft = Double(ttftDur.components.seconds) + Double(ttftDur.components.attoseconds) / 1e18

        var generatedTextIDs: [Int32] = []
        var generatedAudioFrames: [[Int32]] = []
        var ttfa: Double? = nil
        var stopReason: LFM3OmniStopReason = .maxTokens
        let textCfg = LFM3SamplingConfig(temperature: temperature, topP: 1.0, topK: 50, minP: 0.0, repetitionPenalty: 1.0, maxTokens: maxTokens)

        switch mode {
        case .text:
            if temperature <= 0.0 {
                let first = LFM3StatefulDecoder.sampleToken(logits: logits, history: [], config: .greedy)
                if first == LFM3Tokenizer.eosID {
                    stopReason = .endOfTurn
                } else {
                    generatedTextIDs.append(first)
                    let p0 = tokenizer.decode([first], skipSpecialTokens: true)
                    if !p0.isEmpty { onText?(p0) }
                    if maxTokens > 1 {
                        let tokRef = tokenizer
                        let more = try await decoder.decodeGreedyPipelined(
                            seedToken: first,
                            maxTokens: maxTokens - 1,
                            stopToken: LFM3Tokenizer.eosID
                        ) { tok in
                            let piece = tokRef.decode([tok], skipSpecialTokens: true)
                            if !piece.isEmpty { onText?(piece) }
                        }
                        generatedTextIDs.append(contentsOf: more)
                        if generatedTextIDs.count < maxTokens { stopReason = .endOfTurn }
                    }
                }
            } else {
                for _ in 0..<maxTokens {
                    let next = LFM3StatefulDecoder.sampleToken(logits: logits, history: generatedTextIDs, config: textCfg)
                    if next == LFM3Tokenizer.eosID { stopReason = .endOfTurn; break }
                    generatedTextIDs.append(next)
                    let piece = tokenizer.decode([next], skipSpecialTokens: true)
                    if !piece.isEmpty { onText?(piece) }
                    (logits, hiddenOpt) = try await decoder.step(tokenID: next)
                }
            }

        case .audio:
            for _ in 0..<maxTokens {
                guard let h = hiddenOpt else { break }
                let frame = try await sampleAudioFrame(
                    hidden: h, history: generatedAudioFrames,
                    temperature: audioTemperature, topK: audioTopK, repetitionPenalty: audioRepetitionPenalty
                )
                if frame.contains(Self.audioEOSCode) { stopReason = .audioEOS; break }
                generatedAudioFrames.append(frame)
                if ttfa == nil {
                    let d = ContinuousClock.now - tStart
                    ttfa = Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
                }
                let emb = try embedAudioFrame(frame)
                (logits, hiddenOpt) = try await decoder.step(tokenID: LFM3Tokenizer.audioOutTokenID, mmEmbed: emb)
            }

        case .interleaved:
            var textDone = false
            var steps = 0
            while steps < maxTokens {
                if !textDone {
                    for _ in 0..<Self.interleavedNText where steps < maxTokens {
                        let next = LFM3StatefulDecoder.sampleToken(logits: logits, history: generatedTextIDs, config: textCfg)
                        steps += 1
                        if next == LFM3Tokenizer.textEndID || next == LFM3Tokenizer.eosID {
                            textDone = true
                            (logits, hiddenOpt) = try await decoder.step(tokenID: next)
                            break
                        }
                        generatedTextIDs.append(next)
                        let piece = tokenizer.decode([next], skipSpecialTokens: true)
                        if !piece.isEmpty { onText?(piece) }
                        (logits, hiddenOpt) = try await decoder.step(tokenID: next)
                    }
                }
                var hitAudioEOS = false
                for _ in 0..<Self.interleavedNAudio where steps < maxTokens {
                    guard let h = hiddenOpt else { hitAudioEOS = true; break }
                    let frame = try await sampleAudioFrame(
                        hidden: h, history: generatedAudioFrames,
                        temperature: audioTemperature, topK: audioTopK, repetitionPenalty: audioRepetitionPenalty
                    )
                    steps += 1
                    if frame.contains(Self.audioEOSCode) {
                        hitAudioEOS = true
                        stopReason = .audioEOS
                        break
                    }
                    generatedAudioFrames.append(frame)
                    if ttfa == nil {
                        let d = ContinuousClock.now - tStart
                        ttfa = Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
                    }
                    let emb = try embedAudioFrame(frame)
                    (logits, hiddenOpt) = try await decoder.step(tokenID: LFM3Tokenizer.audioOutTokenID, mmEmbed: emb)
                }
                if hitAudioEOS { break }
            }
        }

        let audioWav: [Float]? = generatedAudioFrames.isEmpty ? nil : try await decodeAudioCodesBatch(generatedAudioFrames)
        if let wav = audioWav { onAudio24k?(wav) }
        let fullText = tokenizer.decode(generatedTextIDs, skipSpecialTokens: true)
        return LFM3OmniResponse(
            text: fullText,
            audioSamples24k: audioWav,
            promptTokens: promptCount,
            completionTokens: generatedTextIDs.count,
            audioFrames: generatedAudioFrames.count,
            timeToFirstTokenSeconds: ttft,
            timeToFirstAudioSeconds: ttfa,
            stopReason: stopReason
        )
    }
}
