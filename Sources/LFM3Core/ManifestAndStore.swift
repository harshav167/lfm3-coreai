import CoreAI
import Foundation

public enum LFM3ComputeUnit: String, Sendable, Codable, CaseIterable {
    case gpu
    case neuralEngine = "ane"
    case cpuOnly = "cpu"
    case automatic = "auto"

    public func specializationOptions(expectFrequentReshapes: Bool = true) -> SpecializationOptions {
        var opts: SpecializationOptions
        switch self {
        case .gpu:
            opts = SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .neuralEngine:
            opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .cpuOnly:
            opts = SpecializationOptions.cpuOnly
        case .automatic:
            opts = SpecializationOptions.default
        }
        opts.expectFrequentReshapes = expectFrequentReshapes
        return opts
    }
}

public struct LFM3VariantSpec: Sendable, Codable {
    public let id: String
    public let precision: String
    public let target: String
    public let decoderAsset: String
    public let visionAsset: String?
    public let audioEncoderAsset: String?
    public let depthAsset: String?
    public let codecAsset: String?
    public let totalSizeMB: Double
    public let sha256: [String: String]
}

public struct LFM3Manifest: Sendable, Codable {
    public let modelFamily: String
    public let upstreamRepo: String
    public let upstreamRevision: String
    public let releaseRepo: String
    public let defaultVariant: String
    public let variants: [LFM3VariantSpec]

    public func variant(id: String?) -> LFM3VariantSpec? {
        let target = id ?? defaultVariant
        return variants.first { $0.id == target }
    }
}

/// Resolves local bundles or downloads only the selected Hugging Face variant and requested towers.
public struct LFM3ModelStore: Sendable {
    public let cacheDirectory: URL

    public static var `default`: LFM3ModelStore {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return LFM3ModelStore(
            cacheDirectory: base
                .appendingPathComponent("LFM3CoreAI", isDirectory: true)
                .appendingPathComponent("Models", isDirectory: true)
        )
    }

    public init(cacheDirectory: URL) {
        self.cacheDirectory = cacheDirectory
    }

    public static func loadManifest(at rootURL: URL) throws -> LFM3Manifest {
        let data = try Data(contentsOf: rootURL.appendingPathComponent("manifest.json"))
        return try JSONDecoder().decode(LFM3Manifest.self, from: data)
    }

    public func downloadFile(repoID: String, revision: String = "main", remotePath: String) async throws -> URL {
        let dest = cacheDirectory
            .appendingPathComponent(repoID.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)
            .appendingPathComponent(remotePath)

        if FileManager.default.fileExists(atPath: dest.path) {
            return dest
        }
        try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)

        let encoded = remotePath.split(separator: "/").map {
            $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0)
        }.joined(separator: "/")
        guard let url = URL(string: "https://huggingface.co/\(repoID)/resolve/\(revision)/\(encoded)") else {
            throw NSError(domain: "LFM3ModelStore", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid HF URL"])
        }

        var req = URLRequest(url: url)
        if let token = ProcessInfo.processInfo.environment["HF_TOKEN"] {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        let (tmpURL, response) = try await URLSession.shared.download(for: req)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw NSError(domain: "LFM3ModelStore", code: code, userInfo: [NSLocalizedDescriptionKey: "HTTP \(code) downloading \(url)"])
        }
        if FileManager.default.fileExists(atPath: dest.path) {
            try FileManager.default.removeItem(at: dest)
        }
        try FileManager.default.moveItem(at: tmpURL, to: dest)
        return dest
    }

    /// Download `manifest.json`, tokenizer, host tables, and only the requested `.aimodel` assets for `variantID`.
    public func downloadVariant(
        repoID: String,
        revision: String = "main",
        variantID: String? = nil,
        includeVision: Bool = true,
        includeAudioInput: Bool = true,
        includeSpeechOutput: Bool = true
    ) async throws -> URL {
        let manifestURL = try await downloadFile(repoID: repoID, revision: revision, remotePath: "manifest.json")
        let root = manifestURL.deletingLastPathComponent()
        let manifest = try Self.loadManifest(at: root)
        let resolvedID = variantID ?? manifest.defaultVariant
        guard let spec = manifest.variant(id: resolvedID) else {
            throw NSError(domain: "LFM3ModelStore", code: 2, userInfo: [NSLocalizedDescriptionKey: "Unknown variant '\(resolvedID)'"])
        }

        _ = try await downloadFile(repoID: repoID, revision: revision, remotePath: "tokenizer.json")
        if includeSpeechOutput && spec.depthAsset != nil {
            _ = try await downloadFile(repoID: repoID, revision: revision, remotePath: "codebook_embed.f16")
            _ = try await downloadFile(repoID: repoID, revision: revision, remotePath: "istft_window.f32")
        }

        var assets = [spec.decoderAsset]
        if includeVision, let v = spec.visionAsset { assets.append(v) }
        if includeAudioInput, let a = spec.audioEncoderAsset { assets.append(a) }
        if includeSpeechOutput {
            if let d = spec.depthAsset { assets.append(d) }
            if let c = spec.codecAsset { assets.append(c) }
        }
        for asset in Set(assets) {
            for f in ["main.hash", "main.mlirb", "metadata.json"] {
                _ = try await downloadFile(repoID: repoID, revision: revision, remotePath: "\(asset)/\(f)")
            }
        }
        return root
    }
}

/// Helper to load a Core AI model + function with one-shot `AIModelCache` eviction recovery.
public func loadCoreAIModelAndFunctions(
    at url: URL,
    options: SpecializationOptions,
    functionNames: [String]
) async throws -> (AIModel, [String: InferenceFunction]) {
    func attempt() async throws -> (AIModel, [String: InferenceFunction]) {
        let model = try await AIModel(contentsOf: url, options: options)
        var fns: [String: InferenceFunction] = [:]
        for name in functionNames {
            fns[name] = try model.loadFunction(named: name)
        }
        return (model, fns)
    }

    do {
        return try await attempt()
    } catch {
        // Evicted specialization cache recovery: delete cached entry and retry once.
        try? AIModelCache.default.deleteEntries(for: url)
        return try await attempt()
    }
}
