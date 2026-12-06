#ifndef PHASE_D_MVP02_B_SMR_VARIANTS_HPP
#define PHASE_D_MVP02_B_SMR_VARIANTS_HPP

#include "benchmark_variant.hpp"
#include "../phase_d_mvp01_b_selection_table/selection_table.hpp"

namespace phase_d_mvp02::smr {

void ValidateSmrIds(const SmrIds &ids);

class B0ScanFind final : public IVariant {
public:
    std::string Name() const override { return "B0"; }
    void Write(FloatView source, FloatBuffer *destination) override;
    PrepareStats Prepare(const PrepareInput &input) override;
    ReadResult Read(OutputWorkspace *workspace) override;

private:
    FloatView bank_;
    FloatView spatial_;
    FloatView temporal_;
    SharedSmrIds ids_;
    bool filtered_ = false;
    int tpos_ = 0;
    bool prepared_ = false;
};

class B1SelectionTable final : public IVariant {
public:
    std::string Name() const override { return "B1"; }
    void Write(FloatView source, FloatBuffer *destination) override;
    PrepareStats Prepare(const PrepareInput &input) override;
    ReadResult Read(OutputWorkspace *workspace) override;

private:
    phase_d_mvp01_b::SelectionTable table_;
    FloatView bank_;
    FloatView spatial_;
    FloatView temporal_;
    SharedSmrIds ids_;
    bool filtered_ = false;
    int tpos_ = 0;
    bool prepared_ = false;
    bool constructor_counted_ = false;
};

class B2DirectSmr final : public IVariant {
public:
    std::string Name() const override { return "B2"; }
    void Write(FloatView source, FloatBuffer *destination) override;
    PrepareStats Prepare(const PrepareInput &input) override;
    ReadResult Read(OutputWorkspace *workspace) override;

private:
    FloatView bank_;
    FloatView spatial_;
    FloatView temporal_;
    SharedSmrIds ids_;
    const int64_t *ids_data_ = nullptr;
    bool filtered_ = false;
    int tpos_ = 0;
    bool prepared_ = false;
};

}  // namespace phase_d_mvp02::smr

#endif  // PHASE_D_MVP02_B_SMR_VARIANTS_HPP
