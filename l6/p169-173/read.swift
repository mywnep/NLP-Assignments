import AppKit
import Foundation
import Vision

struct ReadLine: Codable {
    let text: String
    let box: [Int] // left, top, right, bottom in pixels
}

struct Page: Codable {
    let width: Int
    let height: Int
    let lines: [ReadLine]
    let feeRows: [String: Int]?
    let checks: [String: [Bool]]?
}

var pages: [Page] = []
for path in CommandLine.arguments.dropFirst() {
    let source = URL(fileURLWithPath: path)
    guard let data = CGImageSourceCreateWithURL(source as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(data, 0, nil) else {
        throw CocoaError(.fileReadCorruptFile)
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    try VNImageRequestHandler(cgImage: image).perform([request])
    let w = Double(image.width), h = Double(image.height)
    let lines = (request.results ?? []).compactMap { item -> ReadLine? in
        guard let text = item.topCandidates(1).first?.string else { return nil }
        let b = item.boundingBox
        return ReadLine(text: text, box: [Int(b.minX * w), Int((1-b.maxY) * h),
                                           Int(b.maxX * w), Int((1-b.minY) * h)])
    }
    let expected = ["零件费": 4800, "现场工时费": 1200]
    let labels = lines.filter { expected[$0.text] != nil && $0.box[0] < image.width / 2 }
    let amounts = lines.filter { Int($0.text) != nil && $0.box[0] > image.width / 2 }
    var pairs = [String: Int]()
    for label in labels {
        let sameRow = amounts.filter { min($0.box[3],label.box[3]) > max($0.box[1],label.box[1]) }
        if sameRow.count == 1 { pairs[label.text] = Int(sameRow[0].text) }
    }
    var checks: [String: [Bool]]? = nil
    if let part = pairs["零件费"], let labor = pairs["现场工时费"] {
        let swapped = ["零件费": labor, "现场工时费": part]
        let evaluate: ([String: Int]) -> [Bool] = { rows in
            [rows.values.sorted() == expected.values.sorted(),
             rows.values.reduce(0,+) == expected.values.reduce(0,+), rows == expected]
        }
        checks = ["fromImage": evaluate(pairs), "swapped": evaluate(swapped)]
    }
    pages.append(Page(width: image.width, height: image.height, lines: lines,
                      feeRows: labels.isEmpty ? nil : pairs, checks: checks))
}
let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
FileHandle.standardOutput.write(try encoder.encode(pages))
