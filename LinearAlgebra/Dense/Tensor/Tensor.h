
#pragma once

#include "Dense/Padding.h"
#include "Dense/Storage.h"
#include "TensorBase.h"
#include "TensorView.h"

#include <vector>

namespace la
{
	template<typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t PaddedRowsT, std::size_t PaddedColsT,
			 std::size_t PaddedSlicesT>
	class Tensor
		: public TensorBase<Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>, T, ProviderT, LayoutT, RowsT, ColsT, SlicesT,
							Dynamic, Dynamic, Dynamic>
	{
		static_assert(!std::is_const_v<T>, "Owning Tensor<T, ...> must use a non-const T; use TensorView<const T, ...> for read-only views");
		static_assert(detail::IsValidStaticPadding(RowsT, PaddedRowsT), "PaddedRowsT must be >= RowsT");
		static_assert(detail::IsValidStaticPadding(ColsT, PaddedColsT), "PaddedColsT must be >= ColsT");
		static_assert(detail::IsValidStaticPadding(SlicesT, PaddedSlicesT), "PaddedSlicesT must be >= SlicesT");

	public:
		using TensorBaseType = TensorBase<Tensor<T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>, T, ProviderT, LayoutT, RowsT, ColsT,
										  SlicesT, Dynamic, Dynamic, Dynamic>;
		using ScalarType = typename TensorBaseType::ScalarType;
		static constexpr MathDomain Domain = TensorBaseType::Domain;
		static constexpr TensorLayout Layout = LayoutT;
		static constexpr bool IsView = false;
		static constexpr std::size_t StaticPaddedRows = PaddedRowsT;
		static constexpr std::size_t StaticPaddedCols = PaddedColsT;
		static constexpr std::size_t StaticPaddedSlices = PaddedSlicesT;
		static constexpr bool UseStaticStorage = OnHost<ProviderT>() && (RowsT != Dynamic) && (ColsT != Dynamic) && (SlicesT != Dynamic);

	private:
		friend TensorBaseType;

		static constexpr bool PadRowsFast = (TensorLayoutTraits<LayoutT>::Order[0] == 0);
		static constexpr bool PadColsFast = (TensorLayoutTraits<LayoutT>::Order[0] == 1);
		static constexpr bool PadSlicesFast = (TensorLayoutTraits<LayoutT>::Order[0] == 2);

		static constexpr std::size_t DefaultStaticPaddedRows() noexcept
		{
			if constexpr (PaddedRowsT != Dynamic)
				return PaddedRowsT;
			else if constexpr (RowsT == Dynamic || RowsT == 0)
				return 0;
			else
				return Padded<PadRowsFast, T, ProviderT>(RowsT);
		}
		static constexpr std::size_t DefaultStaticPaddedCols() noexcept
		{
			if constexpr (PaddedColsT != Dynamic)
				return PaddedColsT;
			else if constexpr (ColsT == Dynamic || ColsT == 0)
				return 0;
			else
				return Padded<PadColsFast, T, ProviderT>(ColsT);
		}
		static constexpr std::size_t DefaultStaticPaddedSlices() noexcept
		{
			if constexpr (PaddedSlicesT != Dynamic)
				return PaddedSlicesT;
			else if constexpr (SlicesT == Dynamic || SlicesT == 0)
				return 0;
			else
				return Padded<PadSlicesFast, T, ProviderT>(SlicesT);
		}

		static constexpr std::size_t StaticCapacity =
			UseStaticStorage ? (DefaultStaticPaddedRows() * DefaultStaticPaddedCols() * DefaultStaticPaddedSlices()) : std::size_t { 0 };
		using StorageType = std::conditional_t<UseStaticStorage, detail::StaticStorage<T, StaticCapacity>, detail::DynamicStorage<T, ProviderT>>;

		void AllocatePadded(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const std::size_t paddedRows, const std::size_t paddedCols,
							const std::size_t paddedSlices) noexcept;
		void Deallocate() noexcept;

	public:
		Tensor() noexcept;
		Tensor(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices) noexcept;
		Tensor(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const T value) noexcept;

		explicit Tensor(const TensorPaddedShape paddedShape) noexcept
			requires (RowsT != Dynamic && ColsT != Dynamic && SlicesT != Dynamic);

		Tensor(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const TensorPaddedShape paddedShape) noexcept;
		Tensor(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices, const T value, const TensorPaddedShape paddedShape) noexcept;

		Tensor(const Tensor& rhs) noexcept;
		Tensor(Tensor&& rhs) noexcept;
		template<TensorExpression OtherTenT>
		explicit Tensor(const OtherTenT& rhs) noexcept;
		explicit Tensor(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices) noexcept;

		Tensor& operator=(const Tensor& rhs) noexcept;
		Tensor& operator=(Tensor&& rhs) noexcept;
		template<TensorExpression OtherTenT>
		Tensor& operator=(const OtherTenT& rhs) noexcept;

		~Tensor() noexcept;

	private:
		[[nodiscard]] constexpr const T* DataImpl() const noexcept { return _storage.Data(); }
		[[nodiscard]] constexpr T* DataImpl() noexcept { return _storage.Data(); }
		[[nodiscard]] constexpr std::size_t RowsImpl() const noexcept { return _nRows.Get(); }
		[[nodiscard]] constexpr std::size_t ColsImpl() const noexcept { return _nCols.Get(); }
		[[nodiscard]] constexpr std::size_t SlicesImpl() const noexcept { return _nSlices.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedRowsImpl() const noexcept { return _paddedRows.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedColsImpl() const noexcept { return _paddedCols.Get(); }
		[[nodiscard]] constexpr std::size_t PaddedSlicesImpl() const noexcept { return _paddedSlices.Get(); }
		[[nodiscard]] constexpr std::size_t StrideRowImpl() const noexcept { return _strides[0]; }
		[[nodiscard]] constexpr std::size_t StrideColImpl() const noexcept { return _strides[1]; }
		[[nodiscard]] constexpr std::size_t StrideSliceImpl() const noexcept { return _strides[2]; }

		[[no_unique_address]] detail::ExtentStorage<RowsT> _nRows {};
		[[no_unique_address]] detail::ExtentStorage<ColsT> _nCols {};
		[[no_unique_address]] detail::ExtentStorage<SlicesT> _nSlices {};
		[[no_unique_address]] detail::ExtentStorage<PaddedRowsT> _paddedRows {};
		[[no_unique_address]] detail::ExtentStorage<PaddedColsT> _paddedCols {};
		[[no_unique_address]] detail::ExtentStorage<PaddedSlicesT> _paddedSlices {};
		std::array<std::size_t, 3> _strides { 1, 0, 0 };
		StorageType _storage {};
	};

	template<typename DerivedT, typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	[[nodiscard]] Tensor<std::remove_const_t<T>, ProviderT, LayoutT, RowsT, ColsT, SlicesT>
	operator*(const std::remove_const_t<T> alpha,
			  const TensorBase<DerivedT, T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>& ten) noexcept
	{
		return ten * alpha;
	}

	template<typename DerivedT, typename T, Provider ProviderT, TensorLayout LayoutT, std::size_t RowsT, std::size_t ColsT, std::size_t SlicesT, std::size_t StrideRowT,
			 std::size_t StrideColT, std::size_t StrideSliceT>
	std::ostream& operator<<(std::ostream& os,
							 const TensorBase<DerivedT, T, ProviderT, LayoutT, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>& ten) noexcept;

	template<typename T, Provider ProviderT, TensorLayout LayoutT = TensorLayout::RowColSlice>
	[[nodiscard]] constexpr Tensor<T, ProviderT, LayoutT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols,
																   const std::size_t nSlices) noexcept;

	template<typename T, Provider ProviderT, TensorLayout LayoutT = TensorLayout::RowColSlice>
	[[nodiscard]] Tensor<T, ProviderT, LayoutT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices,
															  const unsigned seed = 1234) noexcept;

	template<typename T, Provider ProviderT, TensorLayout LayoutT = TensorLayout::RowColSlice>
	[[nodiscard]] Tensor<T, ProviderT, LayoutT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const std::size_t nSlices,
															   const unsigned seed = 1234) noexcept;

	template<TensorExpression TenT>
	[[nodiscard]] auto ZerosLike(const TenT& ten) noexcept;

	template<TensorExpression TenT>
	[[nodiscard]] auto OnesLike(const TenT& ten) noexcept;

	template<MatrixExpression MatT, TensorExpression TenT>
	[[nodiscard]] Tensor<typename std::remove_cvref_t<MatT>::ScalarType, std::remove_cvref_t<TenT>::ProviderValue, TensorLayout::RowColSlice>
		BatchedMultiply(const MatT& lhs, const TenT& rhs, const MatrixOperation lhsOperation = MatrixOperation::None,
						const MatrixOperation rhsOperation = MatrixOperation::None,
						const typename std::remove_cvref_t<MatT>::ScalarType alpha = typename std::remove_cvref_t<MatT>::ScalarType(1),
						const typename std::remove_cvref_t<MatT>::ScalarType beta = typename std::remove_cvref_t<MatT>::ScalarType(0)) noexcept;

	template<MatrixExpression MatAT, MatrixExpression MatBT>
	[[nodiscard]] Tensor<typename std::remove_cvref_t<MatAT>::ScalarType, std::remove_cvref_t<MatAT>::ProviderValue, TensorLayout::RowColSlice>
		BatchedKroneckerProduct(const MatAT& lhs, const MatBT& rhs,
								const typename std::remove_cvref_t<MatAT>::ScalarType alpha = typename std::remove_cvref_t<MatAT>::ScalarType(1)) noexcept;

	template<MatrixExpression MatAT, MatrixExpression MatBT>
	[[nodiscard]] auto KroneckerProduct(const MatAT& lhs, const MatBT& rhs,
										const typename std::remove_cvref_t<MatAT>::ScalarType alpha = typename std::remove_cvref_t<MatAT>::ScalarType(1)) noexcept
	{
		return BatchedKroneckerProduct(lhs, rhs, alpha);
	}

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using ColumnDepthRowTensor = Tensor<T, ProviderT, TensorLayout::ColumnDepthRow, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using ColumnDepthRowTensorView = TensorView<T, ProviderT, TensorLayout::ColumnDepthRow, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using ColumnRowDepthTensor = Tensor<T, ProviderT, TensorLayout::ColumnRowDepth, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using ColumnRowDepthTensorView = TensorView<T, ProviderT, TensorLayout::ColumnRowDepth, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using DepthColumnRowTensor = Tensor<T, ProviderT, TensorLayout::DepthColumnRow, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using DepthColumnRowTensorView = TensorView<T, ProviderT, TensorLayout::DepthColumnRow, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using DepthRowColumnTensor = Tensor<T, ProviderT, TensorLayout::DepthRowColumn, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using DepthRowColumnTensorView = TensorView<T, ProviderT, TensorLayout::DepthRowColumn, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using RowColumnDepthTensor = Tensor<T, ProviderT, TensorLayout::RowColumnDepth, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using RowColumnDepthTensorView = TensorView<T, ProviderT, TensorLayout::RowColumnDepth, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using RowDepthColumnTensor = Tensor<T, ProviderT, TensorLayout::RowDepthColumn, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using RowDepthColumnTensorView = TensorView<T, ProviderT, TensorLayout::RowDepthColumn, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t PaddedRowsT = Dynamic,
			 std::size_t PaddedColsT = Dynamic, std::size_t PaddedSlicesT = Dynamic>
	using Cube = Tensor<T, ProviderT, TensorLayout::RowColSlice, RowsT, ColsT, SlicesT, PaddedRowsT, PaddedColsT, PaddedSlicesT>;

	template<typename T, Provider ProviderT, std::size_t RowsT = Dynamic, std::size_t ColsT = Dynamic, std::size_t SlicesT = Dynamic, std::size_t StrideRowT = Dynamic,
			 std::size_t StrideColT = Dynamic, std::size_t StrideSliceT = Dynamic>
	using CubeView = TensorView<T, ProviderT, TensorLayout::RowColSlice, RowsT, ColsT, SlicesT, StrideRowT, StrideColT, StrideSliceT>;
}	 // namespace la

#include "Dense/Tensor/TensorBase.tpp"
#include "Dense/Tensor/Tensor.tpp"
