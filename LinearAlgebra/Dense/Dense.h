
#pragma once

#include "Vector/Vector.h"
#include "Matrix/Matrix.h"
#include "Tensor/Tensor.h"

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
		using Vector = la::Vector<T, defaultHostDomain, Size, PaddedSize>;

		template<typename T, std::size_t Size = la::Dynamic, std::size_t Stride = la::Dynamic>
		using VectorView = la::VectorView<T, defaultHostDomain, Size, Stride>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using DenseMatrix = la::DenseMatrix<T, defaultHostDomain, Layout, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t RowStride = la::Dynamic, std::size_t ColStride = la::Dynamic>
		using DenseMatrixView = la::DenseMatrixView<T, defaultHostDomain, Layout, Rows, Cols, RowStride, ColStride>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using ColumnWiseMatrix = la::ColumnWiseMatrix<T, defaultHostDomain, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using RowWiseMatrix = la::RowWiseMatrix<T, defaultHostDomain, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using Matrix = la::Matrix<T, defaultHostDomain, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Tensor = la::Tensor<T, defaultHostDomain, Layout, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic, std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using TensorView = la::TensorView<T, defaultHostDomain, Layout, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic,
				 std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Cube = la::Cube<T, defaultHostDomain, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic,
				 std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using CubeView = la::CubeView<T, defaultHostDomain, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensor = la::RowColumnDepthTensor<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensorView = la::RowColumnDepthTensorView<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensor = la::RowDepthColumnTensor<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensorView = la::RowDepthColumnTensorView<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensor = la::ColumnRowDepthTensor<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensorView = la::ColumnRowDepthTensorView<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensor = la::ColumnDepthRowTensor<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensorView = la::ColumnDepthRowTensorView<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensor = la::DepthRowColumnTensor<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensorView = la::DepthRowColumnTensorView<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensor = la::DepthColumnRowTensor<T, defaultHostDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensorView = la::DepthColumnRowTensorView<T, defaultHostDomain, Rows, Cols, Slices>;
	}	 // namespace host

	namespace device
	{
		template<typename T, std::size_t Size = la::Dynamic, std::size_t PaddedSize = la::Dynamic>
		using Vector = la::Vector<T, defaultDeviceDomain, Size, PaddedSize>;

		template<typename T, std::size_t Size = la::Dynamic, std::size_t Stride = la::Dynamic>
		using VectorView = la::VectorView<T, defaultDeviceDomain, Size, Stride>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using DenseMatrix = la::DenseMatrix<T, defaultDeviceDomain, Layout, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, MatrixLayout Layout = MatrixLayout::ColumnMajor, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t RowStride = la::Dynamic, std::size_t ColStride = la::Dynamic>
		using DenseMatrixView = la::DenseMatrixView<T, defaultDeviceDomain, Layout, Rows, Cols, RowStride, ColStride>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using ColumnWiseMatrix = la::ColumnWiseMatrix<T, defaultDeviceDomain, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using RowWiseMatrix = la::RowWiseMatrix<T, defaultDeviceDomain, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic>
		using Matrix = la::Matrix<T, defaultDeviceDomain, Rows, Cols, PaddedRows, PaddedCols>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic, std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Tensor = la::Tensor<T, defaultDeviceDomain, Layout, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, TensorLayout Layout = TensorLayout::RowColSlice, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic,
				 std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic, std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using TensorView = la::TensorView<T, defaultDeviceDomain, Layout, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t PaddedRows = la::Dynamic,
				 std::size_t PaddedCols = la::Dynamic, std::size_t PaddedSlices = la::Dynamic>
		using Cube = la::Cube<T, defaultDeviceDomain, Rows, Cols, Slices, PaddedRows, PaddedCols, PaddedSlices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic, std::size_t StrideRow = la::Dynamic,
				 std::size_t StrideCol = la::Dynamic, std::size_t StrideSlice = la::Dynamic>
		using CubeView = la::CubeView<T, defaultDeviceDomain, Rows, Cols, Slices, StrideRow, StrideCol, StrideSlice>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensor = la::RowColumnDepthTensor<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowColumnDepthTensorView = la::RowColumnDepthTensorView<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensor = la::RowDepthColumnTensor<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using RowDepthColumnTensorView = la::RowDepthColumnTensorView<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensor = la::ColumnRowDepthTensor<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnRowDepthTensorView = la::ColumnRowDepthTensorView<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensor = la::ColumnDepthRowTensor<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using ColumnDepthRowTensorView = la::ColumnDepthRowTensorView<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensor = la::DepthRowColumnTensor<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthRowColumnTensorView = la::DepthRowColumnTensorView<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensor = la::DepthColumnRowTensor<T, defaultDeviceDomain, Rows, Cols, Slices>;

		template<typename T, std::size_t Rows = la::Dynamic, std::size_t Cols = la::Dynamic, std::size_t Slices = la::Dynamic>
		using DepthColumnRowTensorView = la::DepthColumnRowTensorView<T, defaultDeviceDomain, Rows, Cols, Slices>;
	}	 // namespace device
}	 // namespace la
