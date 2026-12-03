import Foundation

/// Zero-dependency ByteLevel BPE tokenizer reading LFM3 `tokenizer.json` directly.
public final class LFM3Tokenizer: Sendable {
    public static let padID: Int32 = 124893
    public static let bosID: Int32 = 124894
    public static let eosID: Int32 = 124900
    public static let thinkOpenID: Int32 = 124901
    public static let thinkCloseID: Int32 = 124902
    public static let visionStartID: Int32 = 125009
    public static let visionEndID: Int32 = 125010
    public static let audioStartID: Int32 = 125012
    public static let textEndID: Int32 = 125014
    public static let mixedStartID: Int32 = 125015
    public static let videoTokenID: Int32 = 125029
    public static let imageTokenID: Int32 = 125030
    public static let audioTokenID: Int32 = 125031
    public static let audioOutTokenID: Int32 = 125032

    private struct AddedToken: Decodable {
        let id: Int
        let content: String
        let special: Bool?
    }
    private struct ModelSection: Decodable {
        let vocab: [String: Int]
        let merges: [MergeItem]
    }
    private enum MergeItem: Decodable {
        case pair(String, String)
        init(from decoder: Decoder) throws {
            let single = try decoder.singleValueContainer()
            if let s = try? single.decode(String.self) {
                let parts = s.split(separator: " ", maxSplits: 1)
                self = .pair(String(parts[0]), parts.count > 1 ? String(parts[1]) : "")
            } else {
                let arr = try single.decode([String].self)
                self = .pair(arr[0], arr[1])
            }
        }
        var key: String {
            switch self { case .pair(let a, let b): return "\(a)\u{0000}\(b)" }
        }
    }
    private struct TokenizerFile: Decodable {
        let added_tokens: [AddedToken]
        let model: ModelSection
    }

    public let vocabSize: Int
    private let tokenToID: [String: Int32]
    private let idToToken: [String]
    private let mergeRanks: [String: Int]
    private let addedTokensSorted: [(String, Int32)]
    private let specialIDs: Set<Int32>
    private let byteToUnicode: [Character]
    private let unicodeToByte: [Character: UInt8]
    private let preRegex: NSRegularExpression

    public init(tokenizerJSONURL: URL) throws {
        let data = try Data(contentsOf: tokenizerJSONURL)
        let parsed = try JSONDecoder().decode(TokenizerFile.self, from: data)

        var t2i: [String: Int32] = [:]
        t2i.reserveCapacity(parsed.model.vocab.count + parsed.added_tokens.count)
        var maxID = 0
        for (k, v) in parsed.model.vocab {
            t2i[k] = Int32(v)
            if v > maxID { maxID = v }
        }
        var added: [(String, Int32)] = []
        var specials: Set<Int32> = []
        for a in parsed.added_tokens {
            t2i[a.content] = Int32(a.id)
            added.append((a.content, Int32(a.id)))
            if a.special == true { specials.insert(Int32(a.id)) }
            if a.id > maxID { maxID = a.id }
        }
        added.sort { $0.0.count > $1.0.count }

        var i2t = [String](repeating: "", count: maxID + 1)
        for (k, v) in t2i { i2t[Int(v)] = k }

        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(parsed.model.merges.count)
        for (idx, m) in parsed.model.merges.enumerated() {
            ranks[m.key] = idx
        }

        // Standard GPT-2 / HuggingFace ByteLevel bijection
        var bs: [Int] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var b2u = [Character](repeating: "\0", count: 256)
        var u2b: [Character: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            let ch = Character(UnicodeScalar(c)!)
            b2u[b] = ch
            u2b[ch] = UInt8(b)
        }

        let pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        self.preRegex = try NSRegularExpression(pattern: pattern, options: [])
        self.tokenToID = t2i
        self.idToToken = i2t
        self.vocabSize = maxID + 1
        self.mergeRanks = ranks
        self.addedTokensSorted = added
        self.specialIDs = specials
        self.byteToUnicode = b2u
        self.unicodeToByte = u2b
    }

    public func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        // Split around added/special tokens (longest match first)
        var out: [Int32] = []
        var cursor = text.startIndex
        var plainStart = cursor

        func flushPlain(_ end: String.Index) {
            guard plainStart < end else { return }
            let slice = String(text[plainStart..<end])
            let ns = slice as NSString
            let matches = preRegex.matches(in: slice, range: NSRange(location: 0, length: ns.length))
            for m in matches {
                let piece = ns.substring(with: m.range)
                encodeBPEPiece(piece, into: &out)
            }
        }

        while cursor < text.endIndex {
            var matched: (String, Int32)? = nil
            for cand in addedTokensSorted {
                if text[cursor...].hasPrefix(cand.0) {
                    matched = cand
                    break
                }
            }
            if let (tok, id) = matched {
                flushPlain(cursor)
                out.append(id)
                cursor = text.index(cursor, offsetBy: tok.count)
                plainStart = cursor
            } else {
                cursor = text.index(after: cursor)
            }
        }
        flushPlain(text.endIndex)
        return out
    }

    private func encodeBPEPiece(_ piece: String, into out: inout [Int32]) {
        var mapped = ""
        mapped.reserveCapacity(piece.utf8.count)
        for b in piece.utf8 {
            mapped.append(byteToUnicode[Int(b)])
        }
        if let direct = tokenToID[mapped] {
            out.append(direct)
            return
        }
        var symbols = mapped.map { String($0) }
        while symbols.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(symbols.count - 1) {
                let key = "\(symbols[i])\u{0000}\(symbols[i + 1])"
                if let r = mergeRanks[key], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            let merged = symbols[bestIdx] + symbols[bestIdx + 1]
            symbols[bestIdx] = merged
            symbols.remove(at: bestIdx + 1)
        }
        for sym in symbols {
            if let id = tokenToID[sym] {
                out.append(id)
            }
        }
    }

    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        var bytes: [UInt8] = []
        var result = ""
        func flushBytes() {
            guard !bytes.isEmpty else { return }
            result.append(String(decoding: bytes, as: UTF8.self))
            bytes.removeAll(keepingCapacity: true)
        }
        for id in ids {
            let idx = Int(id)
            guard idx >= 0 && idx < idToToken.count else { continue }
            if skipSpecialTokens && specialIDs.contains(id) { continue }
            let tok = idToToken[idx]
            if specialIDs.contains(id) || addedTokensSorted.contains(where: { $0.1 == id }) {
                flushBytes()
                result.append(tok)
            } else {
                for ch in tok {
                    if let b = unicodeToByte[ch] {
                        bytes.append(b)
                    }
                }
            }
        }
        flushBytes()
        return result
    }
}

/// Exact ChatML prompt renderer matching upstream `LFM3-Omni-2B` & `LFM3-VL-2B` `chat_template.jinja`.
public enum LFM3ChatTemplate {
    public struct Message: Sendable {
        public let role: String
        public let content: String
        public let thinking: String?
        public init(role: String, content: String, thinking: String? = nil) {
            self.role = role
            self.content = content
            self.thinking = thinking
        }
    }

    public static func render(
        messages: [Message],
        enableThinking: Bool,
        addGenerationPrompt: Bool = true
    ) -> String {
        var out = "<|startoftext|>"
        for msg in messages {
            out += "<|im_start|>\(msg.role)\n"
            if msg.role == "assistant" {
                if let t = msg.thinking, !t.isEmpty {
                    out += "<think>\(t)</think>\n"
                } else {
                    out += "<think></think>\n"
                }
                out += msg.content
            } else {
                out += msg.content
            }
            out += "<|im_end|>\n"
        }
        if addGenerationPrompt {
            out += "<|im_start|>assistant\n"
            if enableThinking {
                out += "<think>"
            } else {
                out += "<think></think>\n"
            }
        }
        return out
    }
}
