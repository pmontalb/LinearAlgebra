
#pragma once

#include "Vector/Vector.h"

#include "Matrix/ColumnWiseMatrix.h"
#include "Matrix/RowWiseMatrix.h"

#include "Tensor/ColumnDepthRowTensor.h"
#include "Tensor/ColumnRowDepthTensor.h"
#include "Tensor/DepthColumnRowTensor.h"
#include "Tensor/DepthRowColumnTensor.h"
#include "Tensor/RowColumnDepthTensor.h"
#include "Tensor/RowDepthColumnTensor.h"

#include "Blas/BlasExtensions.h"
#include "Blas/Level1.h"
#include "Blas/Level2.h"
#include "Blas/Level3.h"
#include "Blas/Tridiagonal/Level3.h"

#include "Lapack/Lapack.h"
#include "Lapack/LapackExtensions.h"

#include "Solvers/CholeskySolver.h"
#include "Solvers/DampedLeastSquaresSolver.h"
#include "Solvers/LeastSquareSolver.h"
#include "Solvers/LinearEquationSolver.h"
#include "Solvers/PluSolver.h"
#include "Solvers/QrSolver.h"
#include "Solvers/SvdSolver.h"

namespace la
{
	namespace host
	{
		template<typename T, std::size_t Size = la::Dynamic, std::size_t PaddedSize = la::Dynamic>
		using Vector = la::Vector<T, defaultHostProvider, Size, PaddedSize>;

		template<typename T, std::size_t Size = la::Dynamic, std::size_t Stride = la::Dynamic>
		using VectorView = la::VectorView<T, defaultHostProvider, Size, Stride>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using DenseMatrix = la::DenseMatrix<T, defaultHostProvider, Layout, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t RowStride = la::Dynamic, std::size_t ColStride = la::Dynamic>
		using DenseMatrixView = la::DenseMatrixView<T, defaultHostProvider, Layout, Rows, Cols, RowStride, ColStride>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using ColumnWiseMatrix = la::ColumnWiseMatrix<T, defaultHostProvider, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using RowWiseMatrix = la::RowWiseMatrix<T, defaultHostProvider, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using Matrix = la::Matrix<T, defaultHostProvider, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Tensor = la::Tensor<T, defaultHostProvider, Layout, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic, std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using TensorView = la::TensorView<T, defaultHostProvider, Layout, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic,
				 std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Cube = la::Cube<T, defaultHostProvider, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic,
				 std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using CubeView = la::CubeView<T, defaultHostProvider, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensor = la::RowColumnDepthTensor<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensorView = la::RowColumnDepthTensorView<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensor = la::RowDepthColumnTensor<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensorView = la::RowDepthColumnTensorView<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensor = la::ColumnRowDepthTensor<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensorView = la::ColumnRowDepthTensorView<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensor = la::ColumnDepthRowTensor<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensorView = la::ColumnDepthRowTensorView<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensor = la::DepthRowColumnTensor<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensorView = la::DepthRowColumnTensorView<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensor = la::DepthColumnRowTensor<T, defaultHostProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensorView = la::DepthColumnRowTensorView<T, defaultHostProvider, Rows, Cols, Slices>;
	}	 // namespace host

	namespace device
	{
		template<typename T, std::size_t Size = la::Dynamic, std::size_t PaddedSize = la::Dynamic>
		using Vector = la::Vector<T, defaultDeviceProvider, Size, PaddedSize>;

		template<typename T, std::size_t Size = la::Dynamic, std::size_t Stride = la::Dynamic>
		using VectorView = la::VectorView<T, defaultDeviceProvider, Size, Stride>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using DenseMatrix = la::DenseMatrix<T, defaultDeviceProvider, Layout, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t RowStride = la::Dynamic, std::size_t ColStride = la::Dynamic>
		using DenseMatrixView = la::DenseMatrixView<T, defaultDeviceProvider, Layout, Rows, Cols, RowStride, ColStride>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using ColumnWiseMatrix = la::ColumnWiseMatrix<T, defaultDeviceProvider, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using RowWiseMatrix = la::RowWiseMatrix<T, defaultDeviceProvider, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using Matrix = la::Matrix<T, defaultDeviceProvider, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Tensor = la::Tensor<T, defaultDeviceProvider, Layout, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic, std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using TensorView = la::TensorView<T, defaultDeviceProvider, Layout, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic,
				 std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Cube = la::Cube<T, defaultDeviceProvider, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic,
				 std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using CubeView = la::CubeView<T, defaultDeviceProvider, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensor = la::RowColumnDepthTensor<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensorView = la::RowColumnDepthTensorView<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensor = la::RowDepthColumnTensor<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensorView = la::RowDepthColumnTensorView<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensor = la::ColumnRowDepthTensor<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensorView = la::ColumnRowDepthTensorView<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensor = la::ColumnDepthRowTensor<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensorView = la::ColumnDepthRowTensorView<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensor = la::DepthRowColumnTensor<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensorView = la::DepthRowColumnTensorView<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensor = la::DepthColumnRowTensor<T, defaultDeviceProvider, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensorView = la::DepthColumnRowTensorView<T, defaultDeviceProvider, Rows, Cols, Slices>;
	}	 // namespace device
}	 // namespace la
