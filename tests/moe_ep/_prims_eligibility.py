"""Qualification checks shared by the multi-rank Prims-TS test cases."""


def unavailable_prims_case(quant_pair, capabilities, native_arch_support):
    for (major, minor), native in zip(capabilities, native_arch_support, strict=True):
        if (major, minor) != (10, 7):
            continue
        if quant_pair != ("NVFP4", "NVFP4"):
            return "Prims-TS on SM107 is qualified for NVFP4 x NVFP4 only"
        if not native:
            return "Prims-TS needs a CuTe DSL that natively targets SM107"
    return None
