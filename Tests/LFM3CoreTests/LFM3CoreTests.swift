import Foundation
import Testing
@testable import LFM3Core
@testable import LFM3Omni
@testable import LFM3VL

@Suite("LFM3CoreAI Unit Contracts")
struct LFM3CoreTests {
    @Test("smartResize preserves aspect ratio and rounds to factor 32")
    func smartResizeContract() {
        let (h1, w1) = LFM3VisionPreprocessor.smartResize(height: 360, width: 640)
        #expect(h1 % 32 == 0 && w1 % 32 == 0)
        #expect(h1 == 352 && w1 == 640)
        let (h2, w2) = LFM3VisionPreprocessor.smartResize(height: 640, width: 360)
        #expect(h2 == 640 && w2 == 352)
    }

    @Test("2D axial RoPE produces finite FP16 values with expected count")
    func axialRoPEContract() {
        let (c, s) = LFM3VisionPreprocessor.computeAxialRoPE2D(hM: 8, wM: 12)
        #expect(c.count == 8 * 12 * 4 * 64)
        #expect(s.count == 8 * 12 * 4 * 64)
        let cFinite = c.allSatisfy(\.isFinite)
        let sFinite = s.allSatisfy(\.isFinite)
        #expect(cFinite)
        #expect(sFinite)
    }

    @Test("16 kHz Slaney log-mel frontend matches frame/token math")
    func audioFrontendContract() {
        let wav = [Float](repeating: 0.0, count: 16_000)
        let (mel, tMel, nTok) = LFM3OmniAudioFrontend.extractLogMel(samples: wav)
        #expect(tMel == 99)
        #expect(nTok == 13)
        #expect(mel.count == 128 * 99)
        let melFinite = mel.allSatisfy(\.isFinite)
        #expect(melFinite)
    }

    @Test("ChatML template distinguishes thinking vs non-thinking assistant opener")
    func chatTemplateContract() {
        let omniPrompt = LFM3ChatTemplate.render(messages: [.init(role: "user", content: "Hi")], enableThinking: false)
        #expect(omniPrompt.hasSuffix("<|im_start|>assistant\n<think></think>\n"))
        let vlPrompt = LFM3ChatTemplate.render(messages: [.init(role: "user", content: "Hi")], enableThinking: true)
        #expect(vlPrompt.hasSuffix("<|im_start|>assistant\n<think>"))
    }
}
