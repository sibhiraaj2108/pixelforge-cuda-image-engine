#include "image_processing.h"
#include "cpu_processing.h"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {

        std::map<std::string, std::string> args = {
            {"--input", "dataset/images"},
            {"--output", "output"},
            {"--results", "results"},
            {"--batch-size", "100"},
            {"--threads", "256"},
            {"--limit", "1000"},
            {"--threshold", "128"},
            {"--operation", "all"}
        };

        for (int i=1; i<argc; ++i) {

            std::string key = argv[i];

            if (key == "--help") {
                for (const auto& a : args)
                    std::cout << a.first << " "
                              << a.second << '\n';

                std::cout << "--benchmark: timing enabled\n";
                return 0;
            }

            if (key == "--benchmark") continue;

            if (!args.count(key) || i+1 == argc)
                throw std::runtime_error(
                    "Invalid argument: "+key
                );

            args[key] = argv[++i];
        }

        int batch = std::stoi(args["--batch-size"]);
        int threads = std::stoi(args["--threads"]);
        int limit = std::stoi(args["--limit"]);
        int threshold = std::stoi(args["--threshold"]);

        if (batch<1 || batch>10000 ||
            limit<1 || threads<1 || threads>1024 ||
            threshold<0 || threshold>255 ||
            args["--operation"]!="all")
            throw std::runtime_error("Invalid options");

        std::vector<fs::path> paths;

        for (auto& p :
             fs::directory_iterator(args["--input"])) {

            if (p.is_regular_file() &&
                p.path().extension()==".png")
                paths.push_back(p.path());
        }

        std::sort(paths.begin(), paths.end());

        if (paths.size() < static_cast<size_t>(limit))
            throw std::runtime_error("Insufficient PNG images");

        paths.resize(limit);

        fs::path output = args["--output"];
        fs::path results = args["--results"];

        fs::create_directories(results);

        const std::vector<std::string> names = {
            "grayscale",
            "gaussian_blur",
            "sobel_edges",
            "threshold",
            "median_filter"
        };

        for (auto& name : names)
            fs::create_directories(output/name);

        std::ofstream csv(
            results/"performance_results.csv"
        );

        if (!csv)
            throw std::runtime_error("Cannot open report");

        csv << "batch,images,cpu_ms,gpu_kernel_ms,"
               "gpu_total_ms,mismatched_pixels\n";

        csv << std::fixed << std::setprecision(8);

        std::string gpu = GpuName();

        std::cout << "GPU: " << gpu << '\n';

        std::ofstream(results/"gpu_information.txt")
            << gpu << '\n';

        constexpr int w=32, h=32, plane=w*h;

        Bytes warm(3*plane, 127);
        Timing warm_t;

        ProcessGpu(
            warm, 1, w, h,
            threads, threshold, warm_t
        );

        double cpu_total=0;
        double gpu_total=0;
        double kernel_total=0;

        size_t mismatches=0;

        for (size_t offset=0;
             offset<paths.size();
             offset+=batch) {

            int n = static_cast<int>(
                std::min(
                    static_cast<size_t>(batch),
                    paths.size()-offset
                )
            );

            Bytes rgb;
            rgb.reserve(n*plane*3);

            for (int i=0; i<n; ++i) {

                auto img = cv::imread(
                    paths[offset+i].string(),
                    cv::IMREAD_COLOR
                );

                if (img.empty() ||
                    img.cols!=w || img.rows!=h)
                    throw std::runtime_error(
                        "Expected 32x32 PNG: "+
                        paths[offset+i].string()
                    );

                cv::cvtColor(
                    img, img, cv::COLOR_BGR2RGB
                );

                for (int y=0; y<h; ++y)
                    rgb.insert(
                        rgb.end(),
                        img.ptr<uint8_t>(y),
                        img.ptr<uint8_t>(y)+3*w
                    );
            }

            auto begin = std::chrono::steady_clock::now();

            auto cpu = ProcessCpu(
                rgb, n, w, h, threshold
            );

            double cpu_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now()-begin
                ).count();

            Timing t;

            auto dev = ProcessGpu(
                rgb, n, w, h,
                threads, threshold, t
            );

            std::vector<const Bytes*> a = {
                &cpu.gray, &cpu.blur,
                &cpu.edge, &cpu.threshold, &cpu.median
            };

            std::vector<Bytes*> b = {
                &dev.gray, &dev.blur,
                &dev.edge, &dev.threshold, &dev.median
            };

            size_t errors=0;

            for (size_t k=0; k<names.size(); ++k) {

                if (a[k]->size()!=b[k]->size())
                    throw std::runtime_error(
                        "Output size mismatch"
                    );

                for (size_t j=0; j<a[k]->size(); ++j)
                    errors += ((*a[k])[j]!=(*b[k])[j]);

                for (int i=0; i<n; ++i) {

                    cv::Mat img(
                        h, w, CV_8UC1,
                        b[k]->data()+i*plane
                    );

                    auto filename =
                        output/names[k]/
                        paths[offset+i].filename();

                    if (!cv::imwrite(
                            filename.string(), img
                        ))
                        throw std::runtime_error(
                            "Output write failed"
                        );
                }
            }

            cpu_total += cpu_ms;
            gpu_total += t.total_ms;
            kernel_total += t.kernel_ms;
            mismatches += errors;

            csv << offset/batch+1 << ','
                << n << ','
                << cpu_ms << ','
                << t.kernel_ms << ','
                << t.total_ms << ','
                << errors << '\n';

            csv.flush();

            if (!csv)
                throw std::runtime_error("CSV write failed");

            std::cout
                << "Batch " << offset/batch+1
                << ": " << n << " images"
                << "; CPU " << cpu_ms << " ms"
                << "; GPU " << t.total_ms << " ms"
                << "; mismatches " << errors
                << std::endl;
        }

        double speedup =
            gpu_total>0 ? cpu_total/gpu_total : 0;

        std::cout
            << "\nFINAL EXECUTION SUMMARY\n"
            << "Images processed: " << paths.size()
            << "\nOutput images: " << paths.size()*4
            << "\nCPU total ms: " << cpu_total
            << "\nGPU kernel ms: " << kernel_total
            << "\nGPU total ms: " << gpu_total
            << "\nSpeedup: " << speedup
            << "\nMismatches: " << mismatches
            << '\n';

        return mismatches ? 2 : 0;

    } catch (const std::exception& e) {

        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
