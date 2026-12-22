// Native collection of complete histories; no per-draw language conversion.
// Statistics accumulate as draws arrive; only requested sampled records are kept.
#pragma once
#include "file_execution.hpp"
#include "history_efficiency.hpp"
#include <cstring>
#include <string>

namespace magic_native {
struct FileBatch {
    ScientificAccumulator values;
    WeightAccumulator weights;
    HistoryEfficiency efficiency;
    std::vector<std::vector<int>> records;
    // Storage reused by add(); it carries nothing from one draw to the next.
    std::vector<std::optional<ScientificValue>> row;

    explicit FileBatch(bool use_qr = false) { values.use_qr = use_qr; }
    size_t count() const { return values.count; }

    void add(const HistoryResult& result) {
        HistoryContribution computed;
        const auto& contribution =
                result.unit_contribution ? *result.unit_contribution : (computed = result.contribution());
        row.clear();
        row.reserve(contribution.values.size());
        for(const auto& value : contribution.values) row.push_back(value.scientific);
        // Every check precedes the first update, so a failed draw leaves the batch consistent.
        WeightAccumulator::validate(contribution.weight);
        if(!result.samples.empty()) {
            if(records.size() == records.capacity()) {
                if(records.size() == records.max_size()) throw std::length_error("too many sampled records");
                auto capacity = records.size() > records.max_size() / 2
                        ? records.max_size() : std::max(size_t(1), records.size() * 2);
                records.reserve(capacity);
            }
        }
        values.add(row);
        weights.add(contribution.weight);
        efficiency.add(*row[0], row[1], contribution.weight, contribution.noise_weight);
        if(!result.samples.empty()) records.push_back(result.samples);
    }

    void merge(FileBatch other) {
        if(!other.count()) {
            if(other.values.use_qr != values.use_qr)
                throw std::invalid_argument("inconsistent batch QR covariance mode");
            return;
        }
        // Validate compatibility before mutating state.
        if(other.values.use_qr != values.use_qr)
            throw std::invalid_argument("inconsistent batch QR covariance mode");
        if(count()) {
            if(other.values.top.size() != values.top.size())
                throw std::invalid_argument("inconsistent scientific columns");
            if(other.values.stats.has_error != values.stats.has_error)
                throw std::invalid_argument("inconsistent error metric presence");
        }
        if(!other.records.empty()) records.reserve(records.size() + other.records.size());
        values.merge(std::move(other.values));
        weights.merge(other.weights);
        efficiency.merge(other.efficiency);
        for(auto& row : other.records) records.push_back(std::move(row));
    }

    // Lossless host-local binary snapshot for inter-process chunk merging.
    std::string serialize(bool include_records = true) const {
        constexpr uint32_t magic = 0x4D474642U; // "MGFB"
        constexpr uint32_t version = 1U;
        std::string out;
        out.reserve(512);
        auto write = [&](const auto& v) {
            out.append(reinterpret_cast<const char*>(&v), sizeof(v));
        };
        auto write_u8 = [&](bool v) {
            uint8_t b = v ? 1 : 0;
            write(b);
        };
        auto write_moment = [&](const FileOnlineMoment& m) {
            write(m.count);
            write(m.mean);
            write(m.m2);
        };
        auto write_eff = [&](const EfficiencyMoments& m) {
            write(m.mass);
            write(m.mean);
            write(m.m2);
            write(m.exponent);
        };
        uint32_t ld_size = uint32_t(sizeof(long double));
        uint32_t sz_size = uint32_t(sizeof(size_t));
        write(magic);
        write(version);
        write(ld_size);
        write(sz_size);

        // ScientificAccumulator
        write_u8(values.use_qr);
        write(values.count);
        write_u8(values.stats.has_error);
        size_t cols = values.top.size();
        write(cols);
        for(size_t j = 0; j < cols; j++) {
            write_u8(bool(values.top[j]));
            int64_t t = values.top[j].value_or(0);
            write(t);
            write(values.scales[j]);
        }
        write_moment(values.stats.acceptance);
        write_moment(values.stats.error);
        write(values.stats.cross);
        size_t nmoments = values.stats.moments.size();
        write(nmoments);
        for(const auto& m : values.stats.moments) write_moment(m);
        write(values.pair_qr.count);
        write(values.pair_qr.mean);
        write(values.pair_qr.root);
        write(values.pair_qr.scales);

        // WeightAccumulator
        write_u8(bool(weights.top));
        int64_t wtop = weights.top.value_or(0);
        write(wtop);
        write(weights.sum);
        write(weights.squares);
        write(weights.count);

        // HistoryEfficiency
        write(efficiency.count);
        write(efficiency.zeros);
        write_u8(efficiency.missing_error);
        write_u8(efficiency.range_lost);
        write_eff(efficiency.acceptance);
        write_eff(efficiency.proposal);
        write_eff(efficiency.born);
        write_eff(efficiency.weights);
        write_eff(efficiency.weight_squares);

        // Sampled records
        size_t nrec = include_records ? records.size() : 0;
        write(nrec);
        for(size_t j = 0; j < nrec; j++) {
            const auto& row = records[j];
            size_t len = row.size();
            write(len);
            for(int bit : row) {
                int32_t v = int32_t(bit);
                write(v);
            }
        }
        return out;
    }

    static FileBatch deserialize(const char* data, size_t size) {
        size_t pos = 0;
        auto read = [&](auto& v) {
            if(size - pos < sizeof(v)) throw std::invalid_argument("truncated file batch state");
            std::memcpy(&v, data + pos, sizeof(v));
            pos += sizeof(v);
        };
        auto read_u8 = [&]() {
            uint8_t b = 0;
            read(b);
            if(b > 1) throw std::invalid_argument("invalid boolean in file batch state");
            return b != 0;
        };
        auto read_moment = [&](FileOnlineMoment& m) {
            read(m.count);
            read(m.mean);
            read(m.m2);
            if(!std::isfinite(m.mean) || !std::isfinite(m.m2))
                throw std::invalid_argument("nonfinite moment in file batch state");
        };
        auto read_eff = [&](EfficiencyMoments& m) {
            read(m.mass);
            read(m.mean);
            read(m.m2);
            read(m.exponent);
            if(!std::isfinite(m.mass) || !std::isfinite(m.mean) || !std::isfinite(m.m2))
                throw std::invalid_argument("nonfinite efficiency moment in file batch state");
        };
        uint32_t magic = 0, version = 0, ld_size = 0, sz_size = 0;
        read(magic);
        read(version);
        read(ld_size);
        read(sz_size);
        if(magic != 0x4D474642U || version != 1U || ld_size != sizeof(long double) || sz_size != sizeof(size_t))
            throw std::invalid_argument("incompatible file batch state header");

        FileBatch out;
        out.values.use_qr = read_u8();
        read(out.values.count);
        out.values.stats.has_error = read_u8();
        size_t cols = 0;
        read(cols);
        if(out.values.count && cols < 2) throw std::invalid_argument("invalid scientific column count");
        if(cols > (size - pos) / (sizeof(uint8_t) + 2 * sizeof(int64_t)))
            throw std::invalid_argument("scientific column count exceeds buffer");
        out.values.top.resize(cols);
        out.values.scales.resize(cols);
        for(size_t j = 0; j < cols; j++) {
            bool has = read_u8();
            int64_t t = 0;
            read(t);
            if(has) out.values.top[j] = t;
            read(out.values.scales[j]);
        }
        read_moment(out.values.stats.acceptance);
        read_moment(out.values.stats.error);
        read(out.values.stats.cross);
        if(!std::isfinite(out.values.stats.cross)) throw std::invalid_argument("nonfinite covariance");
        size_t nmoments = 0;
        read(nmoments);
        if(nmoments > (size - pos) / (sizeof(size_t) + 2 * sizeof(long double)))
            throw std::invalid_argument("moment count exceeds buffer");
        out.values.stats.moments.resize(nmoments);
        for(size_t j = 0; j < nmoments; j++) read_moment(out.values.stats.moments[j]);
        read(out.values.pair_qr.count);
        read(out.values.pair_qr.mean);
        read(out.values.pair_qr.root);
        read(out.values.pair_qr.scales);
        for(double v : out.values.pair_qr.mean)
            if(!std::isfinite(v)) throw std::invalid_argument("nonfinite QR mean");
        for(double v : out.values.pair_qr.root)
            if(!std::isfinite(v)) throw std::invalid_argument("nonfinite QR root");

        bool has_wtop = read_u8();
        int64_t wtop = 0;
        read(wtop);
        if(has_wtop) out.weights.top = wtop;
        read(out.weights.sum);
        read(out.weights.squares);
        read(out.weights.count);
        if(!std::isfinite(out.weights.sum) || !std::isfinite(out.weights.squares))
            throw std::invalid_argument("nonfinite weight statistics");

        read(out.efficiency.count);
        read(out.efficiency.zeros);
        out.efficiency.missing_error = read_u8();
        out.efficiency.range_lost = read_u8();
        read_eff(out.efficiency.acceptance);
        read_eff(out.efficiency.proposal);
        read_eff(out.efficiency.born);
        read_eff(out.efficiency.weights);
        read_eff(out.efficiency.weight_squares);

        size_t nrec = 0;
        read(nrec);
        if(nrec > (size - pos) / sizeof(size_t)) throw std::invalid_argument("record count exceeds buffer");
        out.records.reserve(nrec);
        for(size_t j = 0; j < nrec; j++) {
            size_t len = 0;
            read(len);
            if(len > (size - pos) / sizeof(int32_t)) throw std::invalid_argument("record length exceeds buffer");
            std::vector<int> row(len);
            for(size_t k = 0; k < len; k++) {
                int32_t v = 0;
                read(v);
                if(v != 0 && v != 1) throw std::invalid_argument("non-binary record in file batch state");
                row[k] = int(v);
            }
            out.records.push_back(std::move(row));
        }
        if(pos != size) throw std::invalid_argument("trailing bytes in file batch state");
        return out;
    }
};
} // namespace magic_native
