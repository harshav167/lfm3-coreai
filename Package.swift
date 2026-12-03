// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "LFM3CoreAI",
    platforms: [
        .macOS("27.0"),
    ],
    products: [
        .library(name: "LFM3Core", targets: ["LFM3Core"]),
        .library(name: "LFM3Omni", targets: ["LFM3Omni"]),
        .library(name: "LFM3VL", targets: ["LFM3VL"]),
        .executable(name: "lfm3-omni", targets: ["lfm3-omni"]),
        .executable(name: "lfm3-vl", targets: ["lfm3-vl"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.5.0"),
    ],
    targets: [
        .target(
            name: "LFM3Core",
            path: "Sources/LFM3Core"
        ),
        .target(
            name: "LFM3Omni",
            dependencies: ["LFM3Core"],
            path: "Sources/LFM3Omni"
        ),
        .target(
            name: "LFM3VL",
            dependencies: ["LFM3Core"],
            path: "Sources/LFM3VL"
        ),
        .executableTarget(
            name: "lfm3-omni",
            dependencies: [
                "LFM3Core",
                "LFM3Omni",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/lfm3-omni"
        ),
        .executableTarget(
            name: "lfm3-vl",
            dependencies: [
                "LFM3Core",
                "LFM3VL",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/lfm3-vl"
        ),
        .testTarget(
            name: "LFM3CoreTests",
            dependencies: ["LFM3Core", "LFM3Omni", "LFM3VL"],
            path: "Tests/LFM3CoreTests"
        ),
    ]
)
