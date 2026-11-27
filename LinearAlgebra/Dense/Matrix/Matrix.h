
#pragma once

#include "Dense/Padding.h"
#include "Dense/Storage.h"
#include "MatrixBase.h"
#include "MatrixView.h"

#include <initializer_list>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t PaddedRowsT, std::size_t PaddedColsT>
	class DenseMatrix
		: public MatrixBase<DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>, T, ProviderT, LayoutT, RowsT, ColsT,
							(LayoutT == MatrixLayout::ColumnMajor ? std::size_t { 1 } : PaddedColsT), (LayoutT == MatrixLayout::RowMajor ? std::size_t { 1 } : PaddedRowsT)>
	{
		static_assert(!std::is_const_v<T>, "Owning DenseMatrix<T, ...> must use a non-const T; use DenseMatrixView<const T, ...> for read-only views");
		static_assert(detail::IsValidStaticPadding(RowsT, PaddedRowsT), "PaddedRowsT must be >= RowsT");
		static_assert(detail::IsValidStaticPadding(ColsT, PaddedColsT), "PaddedColsT must be >= ColsT");

	public:
		using MatrixBaseType = MatrixBase<DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT>, T, ProviderT, LayoutT, RowsT, ColsT,
										  (LayoutT == MatrixLayout::ColumnMajor ? std::size_t { 1 } : PaddedColsT), (LayoutT == MatrixLayout::RowMajor ? std::size_t { 1 } : PaddedRowsT)>;
		using ScalarType = typename MatrixBaseType::ScalarType;
		static constexpr MathDomain Domain = MatrixBaseType::Domain;
		static constexpr MatrixLayout Layout = LayoutT;
		static constexpr bool IsView = false;
		static constexpr std::size_t StaticPaddedRows = PaddedRowsT;
		static constexpr std::size_t StaticPaddedCols = PaddedColsT;
		static constexpr bool UseStaticStorage = OnHost<ProviderT>() && (RowsT != Dynamic) && (ColsT != Dynamic);

	private:
		friend MatrixBaseType;

		static consteval std::size_t DefaultStaticPaddedRows() noexcept
		{
			if constexpr (PaddedRowsT != Dynamic)
				return PaddedRowsT;
			else if constexpr (RowsT == Dynamic || RowsT == 0)
				return 0;
			else
				return Padded<LayoutT == MatrixLayout::ColumnMajor, T, ProviderT>(RowsT);
		}
		static consteval std::size_t DefaultStaticPaddedCols() noexcept
		{
			if constexpr (PaddedColsT != Dynamic)
				return PaddedColsT;
			else if constexpr (ColsT == Dynamic || ColsT == 0)
				return 0;
			else
				return Padded<LayoutT == MatrixLayout::RowMajor, T, ProviderT>(ColsT);
		}

		static constexpr std::size_t StaticCapacity = UseStaticStorage ? (DefaultStaticPaddedRows() * DefaultStaticPaddedCols()) : std::size_t { 0 };
		using StorageType = std::conditional_t<UseStaticStorage, detail::StaticStorage<T, StaticCapacity>, detail::DynamicStorage<T, ProviderT>>;

		void AllocatePadded(const std::size_t nRows, const std::size_t nCols, const std::size_t paddedRows, const std::size_t paddedCols) noexcept;
		void Deallocate() noexcept;

	public:
		DenseMatrix() noexcept;
		explicit DenseMatrix(const std::size_t nRows) noexcept;
		DenseMatrix(const std::size_t nRows, const std::size_t nCols) noexcept;
		DenseMatrix(const std::size_t nRows, const std::size_t nCols, const T value) noexcept;

		explicit DenseMatrix(const MatrixPaddedShape paddedShape) noexcept
			requires (RowsT != Dynamic && ColsT != Dynamic);

		DenseMatrix(const std::size_t nRows, const std::size_t nCols, const MatrixPaddedShape paddedShape) noexcept;
		DenseMatrix(const std::size_t nRows, const std::size_t nCols, const T value, const MatrixPaddedShape paddedShape) noexcept;

		DenseMatrix(const DenseMatrix& rhs) noexcept;
		DenseMatrix(DenseMatrix&& rhs) noexcept;
		template<MatrixExpression OtherMatT>
		explicit DenseMatrix(const OtherMatT& rhs) noexcept;
		template<MatrixExpression OtherMatT>
		explicit DenseMatrix(const OtherMatT& rhs, const std::size_t colStart, const std::size_t colEnd) noexcept;
		explicit DenseMatrix(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols) noexcept;
		template<VectorExpression VecT>
		explicit DenseMatrix(const VecT& rhs) noexcept;
		template<VectorExpression VecT>
		explicit DenseMatrix(const VecT& rhs, const std::size_t startOffset, const std::size_t nRows, const std::size_t nCols) noexcept;

		DenseMatrix& operator=(const DenseMatrix& rhs) noexcept;
		DenseMatrix& operator=(DenseMatrix&& rhs) noexcept;
		template<MatrixExpression OtherMatT>
		DenseMatrix& operator=(const OtherMatT& rhs) noexcept;

		~DenseMatrix() noexcept;

	private:
		[[nodiscard]] constexpr const T* DataImpl() const noexcept { return _storage.Data(); }
		[[nodiscard]] constexpr T* DataImpl() noexcept { return _storage.Data(); }
		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows.Get(); }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedRowsImpl() const noexcept { return _paddedRows.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedColsImpl() const noexcept { return _paddedCols.Get(); }
		[[nodiscard]] constexpr std::size_t RowStrideImpl() const noexcept { return LayoutT == MatrixLayout::ColumnMajor ? std::size_t { 1 } : _paddedCols.Get(); }
		[[nodiscard]] constexpr std::size_t ColStrideImpl() const noexcept { return LayoutT == MatrixLayout::RowMajor ? std::size_t { 1 } : _paddedRows.Get(); }

		[[no_unique_address]] detail::ExtentStorage<RowsT> _nRows {};
		[[no_unique_address]] detail::ExtentStorage<ColsT> _nCols {};
		[[no_unique_address]] detail::ExtentStorage<PaddedRowsT> _paddedRows {};
		[[no_unique_address]] detail::ExtentStorage<PaddedColsT> _paddedCols {};
		StorageType _storage {};
	};

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t PaddedRowsT = Dynamic, std::size_t PaddedColsT = Dynamic>
	using ColumnWiseMatrix = DenseMatrix<T, ProviderT, MatrixLayout::ColumnMajor, RowsT, ColsT, PaddedRowsT, PaddedColsT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t PaddedRowsT = Dynamic, std::size_t PaddedColsT = Dynamic>
	using RowWiseMatrix = DenseMatrix<T, ProviderT, MatrixLayout::RowMajor, RowsT, ColsT, PaddedRowsT, PaddedColsT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t PaddedRowsT = Dynamic, std::size_t PaddedColsT = Dynamic>
	using Matrix = ColumnWiseMatrix<T, ProviderT, RowsT, ColsT, PaddedRowsT, PaddedColsT>;

	template<typename DerivedT, typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	[[nodiscard]] DenseMatrix<std::remove_const_t<T>, ProviderT, LayoutT, RowsT, ColsT>
	operator*(const std::remove_const_t<T> alpha, const MatrixBase<DerivedT, T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>& mat) noexcept
	{
		return mat * alpha;
	}

	template<typename DerivedT, typename T, Provider ProviderT, MatrixLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t RowStrideT, std::size_t ColStrideT>
	std::ostream& operator<<(std::ostream& os, const MatrixBase<DerivedT, T, ProviderT, LayoutT, RowsT, ColsT, RowStrideT, ColStrideT>& mat) noexcept;

	template<typename T, Provider ProviderT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor>
	[[nodiscard]] constexpr DenseMatrix<T, ProviderT, LayoutT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols) noexcept;

	template<typename T, Provider ProviderT, std::size_t RowsT, std::size_t ColsT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic>
		requires (RowsT != Dynamic && ColsT != Dynamic)
	[[nodiscard]] constexpr DenseMatrix<T, ProviderT, LayoutT, RowsT, ColsT, PaddedRowsT, PaddedColsT> LinSpace(const T x0, const T x1) noexcept;

	template<typename T, Provider ProviderT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor>
	[[nodiscard]] constexpr DenseMatrix<T, ProviderT, LayoutT> Eye(const std::size_t nRows) noexcept;

	template<typename T, Provider ProviderT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor>
	[[nodiscard]] DenseMatrix<T, ProviderT, LayoutT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const unsigned seed = 1234) noexcept;

	template<typename T, Provider ProviderT, MatrixLayout LayoutT = MatrixLayout::ColumnMajor>
	[[nodiscard]] DenseMatrix<T, ProviderT, LayoutT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const unsigned seed = 1234) noexcept;

	template<MatrixExpression Mat1T, MatrixExpression Mat2T>
	void RandomShuffleColumnsPair(Mat1T& m1, Mat2T& m2, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	void RandomShuffleColumnsPair(Matrix<T, ProviderT>& m1, Matrix<T, ProviderT>& m2, const unsigned seed = 1234) noexcept;

	template<VectorExpression Vec1T, VectorExpression Vec2T>
	[[nodiscard]] auto KroneckerProduct(const Vec1T& lhs, const Vec2T& rhs, const typename std::remove_cvref_t<Vec1T>::ScalarType alpha = typename std::remove_cvref_t<Vec1T>::ScalarType(1)) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] DenseMatrix<T, ProviderT, MatrixLayout::ColumnMajor> KroneckerProduct(const VectorView<const T, ProviderT>& lhs, const VectorView<const T, ProviderT>& rhs, const T alpha = T(1)) noexcept;

	template<MatrixExpression MatT>
	[[nodiscard]] auto Transpose(const MatT& mat) noexcept;
	template<MatrixExpression OutMatT, MatrixExpression InMatT>
	void Transpose(OutMatT& out, const InMatT& in) noexcept
		requires std::remove_cvref_t<OutMatT>::IsMutable;

	template<MatrixExpression MatT>
	[[nodiscard]] auto ZerosLike(const MatT& mat) noexcept;

	template<MatrixExpression MatT>
	[[nodiscard]] auto OnesLike(const MatT& mat) noexcept;
}	 // namespace la

#include "Dense/Matrix/MatrixBase.tpp"
#include "Dense/Matrix/Matrix.tpp"
