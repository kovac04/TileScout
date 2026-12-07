#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "roofline.hpp"

PYBIND11_MODULE(_native, module) {
    module.doc() = "TileScout CPU cost model.";
    module.attr("__version__") = "0.1.0";
    module.def("features", &tilescout::features);
    module.def("predict", &tilescout::predict);
}
