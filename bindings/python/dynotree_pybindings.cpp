
#include "dynotree/KDTree.h"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

namespace py = pybind11;

template <int Dim, typename Scalar>
Eigen::Matrix<Scalar, Dim, 1> make_point(const Eigen::Ref<const Eigen::Matrix<Scalar, Dim, 1>> &x)
{
  if constexpr (Dim != Eigen::Dynamic) {
    if (x.size() != Dim) {
      throw std::runtime_error(
        "expected vector of size " + std::to_string(Dim) +
        ", got " + std::to_string(x.size()));
    }
  }

  Eigen::Matrix<Scalar, Dim, 1> p;
  if constexpr (Dim != Eigen::Dynamic) {
    // Fixed size: copy element-wise (explicit, predictable)
    for (int i = 0; i < Dim; ++i) {
      p(i) = x(i);
    }
  } else {
    // Dynamic size: just copy
    p = x;
  }
  return p;
}

template <typename T>
void declare_tree(py::module &m, const std::string &name, bool default_init_tree = true) {
  using Scalar = typename T::scalar_t;
  using Point = typename T::point_t;
  constexpr int Dim = Point::RowsAtCompileTime;
  using VecDyn = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  using VecRef = const Eigen::Ref<const VecDyn>&;

  py::class_<typename T::DistanceId>(m, (name + "dp").c_str())
      .def(py::init<>())
      .def_readonly("distance", &T::DistanceId::distance)
      .def_readonly("id", &T::DistanceId::id);

  py::class_<T> cls(m, name.c_str());
  cls.def(py::init<>());
  // For Combined spaces, enforce init_tree with state space argument
  if (default_init_tree) {
    cls.def("init_tree", &T::init_tree, py::arg("runtime_dimension") = -1,
            py::arg("t_state_space") = typename T::state_space_t());
  } else cls.def("init_tree", &T::init_tree);

  cls.def("addPoint",
           [](T &self, VecRef x, typename T::id_t id,
                        bool autosplit) {
             Point p = make_point<Dim, Scalar>(x);
             self.addPoint(p, id, autosplit);
           },
           py::arg("x"),
           py::arg("id"),
           py::arg("autosplit") = true)
      .def("search",
           [](const T &self, VecRef x) {
             Point p = make_point<Dim, Scalar>(x);
             return self.search(p);
           },
           py::arg("x"))
      .def("searchKnn",
           [](const T &self, VecRef x, std::size_t maxPoints) {
             Point p = make_point<Dim, Scalar>(x);
             return self.searchKnn(p, maxPoints);
           },
           py::arg("x"),
           py::arg("maxPoints"))
      .def("searchBall",
           [](const T &self, VecRef x, Scalar maxRadius) {
             Point p = make_point<Dim, Scalar>(x);
             return self.searchBall(p, maxRadius);
           },
           py::arg("x"),
           py::arg("maxRadius"))
      .def("getStateSpace", &T::getStateSpace)
      .def("splitOutstanding", &T::splitOutstanding);
}


template <typename T>
void declare_state_space_x(py::module &m, const std::string &name) {
  using VecX = Eigen::VectorXd;
  py::class_<T>(m, name.c_str())
      .def(py::init<const std::vector<std::string>>())
      // .def(py::init<>())
      .def("interpolate", &T::interpolate)       // add point
      // search
      // set_bounds(lbs: list[np.ndarray], ubs: list[np.ndarray])
      // take lists of numpy arrays and build clean Eigen vectors
      .def(
          "set_bounds",
          [](T &self,
             const std::vector<py::array_t<double,
                 py::array::c_style | py::array::forcecast>> &lbs_py,
             const std::vector<py::array_t<double,
                 py::array::c_style | py::array::forcecast>> &ubs_py) {
            if (lbs_py.size() != ubs_py.size()) {
              throw std::runtime_error(
                  "SpaceX.set_bounds: lbs and ubs must have the same length");
            }

            std::vector<VecX> lbs;
            std::vector<VecX> ubs;
            lbs.reserve(lbs_py.size());
            ubs.reserve(ubs_py.size());

            for (std::size_t i = 0; i < lbs_py.size(); ++i) {
              const auto &lb_arr = lbs_py[i];
              const auto &ub_arr = ubs_py[i];

              auto lb_buf = lb_arr.request();
              auto ub_buf = ub_arr.request();

              // Allow "empty" bounds for spaces like SO2
              if (lb_buf.size == 0 && ub_buf.size == 0) {
                lbs.emplace_back();  // size 0
                ubs.emplace_back();
                continue;
              }

              if (lb_buf.ndim != 1 || ub_buf.ndim != 1) {
                throw std::runtime_error(
                    "SpaceX.set_bounds: each element must be a 1D array");
              }
              if (lb_buf.size != ub_buf.size) {
                throw std::runtime_error(
                    "SpaceX.set_bounds: lb[i] and ub[i] must have same length");
              }

              VecX lb(lb_buf.size);
              VecX ub(ub_buf.size);

              // copy to Eigen safely
              const double *lb_ptr = static_cast<const double *>(lb_buf.ptr);
              const double *ub_ptr = static_cast<const double *>(ub_buf.ptr);
              for (ssize_t j = 0; j < lb_buf.size; ++j) {
                lb(j) = lb_ptr[j];
                ub(j) = ub_ptr[j];
              }

              lbs.push_back(std::move(lb));
              ubs.push_back(std::move(ub));
            }

            // Now call the Combined::set_bounds(vector<VectorXd>, vector<VectorXd>) overload
            self.set_bounds(lbs, ubs);
          },
          py::arg("lbs"),
          py::arg("ubs"))
      .def("sample_uniform", &T::sample_uniform) // search
      .def("distance", &T::distance)
      .def("distance_to_rectangle", &T::distance_to_rectangle);
}

template <typename T>
void declare_state_space(py::module &m, const std::string &name) {

  py::class_<T>(m, name.c_str())
      .def(py::init<>())
      .def("interpolate", &T::interpolate)
      .def("set_bounds", &T::set_bounds)
      .def("sample_uniform", &T::sample_uniform)
      .def("distance", &T::distance)
      .def("distance_to_rectangle", &T::distance_to_rectangle);
}

PYBIND11_MODULE(pydynotree, m) {
  m.doc() = R"pbdoc(
        pydynotree
        -----------------------

        .. currentmodule:: pydynotree

    )pbdoc";

  using R2 = dynotree::Rn<double, 2>;
  using R3 = dynotree::Rn<double, 3>;
  using R4 = dynotree::Rn<double, 4>;
  using R5 = dynotree::Rn<double, 5>;
  using R6 = dynotree::Rn<double, 6>;
  using R7 = dynotree::Rn<double, 7>;
  using RX = dynotree::Rn<double, -1>;

  using SO2 = dynotree::SO2<double>;
  using SO3 = dynotree::SO3<double>;

  using R2SO2 = dynotree::R2SO2<double>;
  using R3SO3 = dynotree::R3SO3<double>;

  using Combined = dynotree::Combined<double>;

  declare_state_space<R2>(m, "R2");
  declare_state_space<R3>(m, "R3");
  declare_state_space<R4>(m, "R4");
  declare_state_space<R5>(m, "R5");
  declare_state_space<R6>(m, "R6");
  declare_state_space<R7>(m, "R7");
  declare_state_space<RX>(m, "RX");

  declare_state_space<R2SO2>(m, "R2SO2");
  declare_state_space<R3SO3>(m, "R3SO3");

  declare_state_space<SO3>(m, "SO3");
  declare_state_space<SO2>(m, "SO2");

  declare_state_space_x<Combined>(m, "SpaceX");

  const int bucket_size = 32;
  using TreeRX = dynotree::KDTree<int, -1, bucket_size, double, RX>;
  using TreeR2 = dynotree::KDTree<int, 2, bucket_size, double, R2>;
  using TreeR4 = dynotree::KDTree<int, 4, bucket_size, double, R4>;
  using TreeR7 = dynotree::KDTree<int, 7, bucket_size, double, R7>;
  using TreeR2SO2 = dynotree::KDTree<int, 3, bucket_size, double, R2SO2>;
  using TreeSO3 = dynotree::KDTree<int, 4, bucket_size, double, SO3>;
  using TreeSO2 = dynotree::KDTree<int, 1, bucket_size, double, SO2>;
  using TreeR3SO3 = dynotree::KDTree<int, 7, bucket_size, double, R3SO3>;
  using TreeX = dynotree::KDTree<int, -1, bucket_size, double, Combined>;

  declare_tree<TreeRX>(m, "TreeRX");
  declare_tree<TreeR2>(m, "TreeR2");
  declare_tree<TreeR4>(m, "TreeR4");
  declare_tree<TreeR7>(m, "TreeR7");
  declare_tree<TreeR2SO2>(m, "TreeR2SO2");
  declare_tree<TreeSO3>(m, "TreeSO3");
  declare_tree<TreeSO2>(m, "TreeSO2");
  declare_tree<TreeR3SO3>(m, "TreeR3SO3");
  declare_tree<TreeX>(m, "TreeX", false);

  m.def("srand", [](int seed) { srand(seed); });
  m.def("rand", []() { return rand(); });
  m.def("rand01", []() { return double(rand()) / RAND_MAX; });
}
