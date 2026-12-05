
#pragma once

#include "Routines/Host/Kernels/Sparse/Sparse.h"

namespace la
{
	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseMatrixView<T, ProviderT, FormatT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::View() noexcept
		requires IsMutable
	{
		return SparseMatrixView<T, ProviderT, FormatT>(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), NonZeroes());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseMatrixView<const typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT, FormatT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::View() const noexcept
	{
		return SparseMatrixView<const ScalarType, ProviderT, FormatT>(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), NonZeroes());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseMatrixView<T, ProviderT, FlipSparseFormat(FormatT)> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Transposed() noexcept
		requires IsMutable
	{
		return SparseMatrixView<T, ProviderT, FlipSparseFormat(FormatT)>(ValuesData(), InnerIndicesData(), OuterPointersData(), Cols(), Rows(), NonZeroes());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseMatrixView<const typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT, FlipSparseFormat(FormatT)>
	SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Transposed() const noexcept
	{
		return SparseMatrixView<const ScalarType, ProviderT, FlipSparseFormat(FormatT)>(ValuesData(), InnerIndicesData(), OuterPointersData(), Cols(), Rows(), NonZeroes());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseVectorView<T, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Row(const std::size_t row) noexcept
		requires (IsMutable && FormatT == SparseFormat::CSR && OnHost<ProviderT>())
	{
		LA_ASSUME(row < Rows());
		const int* const rowPtr = OuterPointersData();
		const auto begin = static_cast<std::size_t>(rowPtr[row]);
		const auto end = static_cast<std::size_t>(rowPtr[row + 1]);
		return SparseVectorView<T, ProviderT>(ValuesData() + begin, InnerIndicesData() + begin, end - begin, Cols());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseVectorView<const typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Row(
		const std::size_t row) const noexcept
		requires (FormatT == SparseFormat::CSR && OnHost<ProviderT>())
	{
		LA_ASSUME(row < Rows());
		const int* const rowPtr = OuterPointersData();
		const auto begin = static_cast<std::size_t>(rowPtr[row]);
		const auto end = static_cast<std::size_t>(rowPtr[row + 1]);
		return SparseVectorView<const ScalarType, ProviderT>(ValuesData() + begin, InnerIndicesData() + begin, end - begin, Cols());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseVectorView<T, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Column(const std::size_t col) noexcept
		requires (IsMutable && FormatT == SparseFormat::CSC && OnHost<ProviderT>())
	{
		LA_ASSUME(col < Cols());
		const int* const colPtr = OuterPointersData();
		const auto begin = static_cast<std::size_t>(colPtr[col]);
		const auto end = static_cast<std::size_t>(colPtr[col + 1]);
		return SparseVectorView<T, ProviderT>(ValuesData() + begin, InnerIndicesData() + begin, end - begin, Rows());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	constexpr SparseVectorView<const typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Column(
		const std::size_t col) const noexcept
		requires (FormatT == SparseFormat::CSC && OnHost<ProviderT>())
	{
		LA_ASSUME(col < Cols());
		const int* const colPtr = OuterPointersData();
		const auto begin = static_cast<std::size_t>(colPtr[col]);
		const auto end = static_cast<std::size_t>(colPtr[col + 1]);
		return SparseVectorView<const ScalarType, ProviderT>(ValuesData() + begin, InnerIndicesData() + begin, end - begin, Rows());
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	std::vector<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Get() const noexcept
	{
		std::vector<ScalarType> ret(Size(), ScalarType(0));
		if (NonZeroes() == 0)
			return ret;

		const auto values = Values().Get();
		const auto innerIdx = InnerIndices().Get();
		const auto outerPtr = OuterPointers().Get();

		if constexpr (FormatT == SparseFormat::CSR)
		{
			for (std::size_t r = 0; r < Rows(); ++r)
			{
				const auto begin = static_cast<std::size_t>(outerPtr[r]);
				const auto end = static_cast<std::size_t>(outerPtr[r + 1]);
				for (std::size_t k = begin; k < end; ++k)
				{
					const auto c = static_cast<std::size_t>(innerIdx[k]);
					ret[c * Rows() + r] = values[k];
				}
			}
		}
		else
		{
			for (std::size_t c = 0; c < Cols(); ++c)
			{
				const auto begin = static_cast<std::size_t>(outerPtr[c]);
				const auto end = static_cast<std::size_t>(outerPtr[c + 1]);
				for (std::size_t k = begin; k < end; ++k)
				{
					const auto r = static_cast<std::size_t>(innerIdx[k]);
					ret[c * Rows() + r] = values[k];
				}
			}
		}

		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	Matrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::AsDense() const noexcept
	{
		Matrix<ScalarType, ProviderT> ret(Rows(), Cols());
		ret.CopyFrom(Get());
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	template<SparseFormat TargetFormat>
	SparseMatrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT, TargetFormat> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ConvertFormat()
		const noexcept
	{
		if constexpr (TargetFormat == FormatT)
		{
			return SparseMatrix<ScalarType, ProviderT, TargetFormat>(View());
		}
		else
		{
			const std::size_t srcOuterSize = OuterSize();
			const std::size_t dstOuterSize = TargetFormat == SparseFormat::CSR ? Rows() : Cols();

			if constexpr (OnHost<ProviderT>())
			{
				const auto converted = la::host::kernel::ConvertCompressedFormat(ValuesData(), InnerIndicesData(), OuterPointersData(), srcOuterSize, dstOuterSize);
				return SparseMatrix<ScalarType, ProviderT, TargetFormat>(converted.values, converted.innerIndices, converted.outerPointers, Rows(), Cols());
			}
			else
			{
				const auto srcValues = Values().Get();
				const auto srcInnerIdx = InnerIndices().Get();
				const auto srcOuterPtr = OuterPointers().Get();
				const auto converted = la::host::kernel::ConvertCompressedFormat(srcValues.data(), srcInnerIdx.data(), srcOuterPtr.data(), srcOuterSize, dstOuterSize);
				return SparseMatrix<ScalarType, ProviderT, TargetFormat>(converted.values, converted.innerIndices, converted.outerPointers, Rows(), Cols());
			}
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	void SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const std::vector<std::size_t> shape { Rows(), Cols() };
		const auto indptr = OuterSize() > 0 ? OuterPointers().Get() : std::vector<int> {};
		const auto indices = NonZeroes() > 0 ? InnerIndices().Get() : std::vector<int> {};
		const auto values = NonZeroes() > 0 ? Values().Get() : std::vector<ScalarType> {};
		npypp::SaveCompressed(file.string(), "shape", shape, { shape.size() }, "w");
		npypp::SaveCompressed(file.string(), "indptr", indptr, { indptr.size() }, "a");
		npypp::SaveCompressed(file.string(), "indices", indices, { indices.size() }, "a");
		npypp::SaveCompressed(file.string(), "data", values, { values.size() }, "a");
	}

	// BLAS
	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	Vector<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Dot(
		const VectorView<const ScalarType, ProviderT>& rhs, const MatrixOperation lhsOperation, const ScalarType alpha, const ScalarType beta) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		Vector<ScalarType, ProviderT> ret(lhsOperation == MatrixOperation::None ? Rows() : Cols(), ScalarType(0));
		Dot(ret, rhs, workBuffer, lhsOperation, alpha, beta);
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	void SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Dot(Vector<ScalarType, ProviderT>& out, const VectorView<const ScalarType, ProviderT>& rhs,
																const MatrixOperation lhsOperation, const ScalarType alpha, const ScalarType beta) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		Dot(out, rhs, workBuffer, lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	void SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Dot(Vector<ScalarType, ProviderT>& out, const VectorView<const ScalarType, ProviderT>& rhs,
																Vector<ScalarType, ProviderT>& workBuffer, const MatrixOperation lhsOperation, const ScalarType alpha,
																const ScalarType beta) const noexcept
	{
		LA_ASSUME(out.IsContiguous());
		LA_ASSUME(rhs.IsContiguous());
		if constexpr (FormatT == SparseFormat::CSC)
		{
			Transposed().Dot(out, rhs, workBuffer, detail::FlipMatrixOperation(lhsOperation), alpha, beta);
			return;
		}
		else
		{
			if constexpr (OnHost<ProviderT>())
			{
				std::uintptr_t workPtr = 0x0;
				std::size_t workSize = 0;
				la::routines::SparseDot<ProviderT>(out.Data(), out.Size(), 0x0, ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), NonZeroes(), rhs.Data(),
												   rhs.Size(), workPtr, workSize, lhsOperation, alpha, beta);
			}
			else
			{
				std::uintptr_t handle = ThirdPartyHandle();
				const bool tempHandle = (handle == 0x0);
				if (tempHandle)
					la::routines::AllocateCsrHandle<ProviderT>(handle, const_cast<ScalarType*>(ValuesData()), const_cast<int*>(InnerIndicesData()),
															   const_cast<int*>(OuterPointersData()), Rows(), Cols(), NonZeroes());

				// NOLINTNEXTLINE
				std::uintptr_t workPtr = reinterpret_cast<std::uintptr_t>(workBuffer.Data());
				std::size_t workSize = workBuffer.PaddedSize() * sizeof(ScalarType);
				const bool allocatedLocally = (workPtr == 0x0);

				la::routines::SparseDot<ProviderT>(out.Data(), out.Size(), handle, ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), NonZeroes(), rhs.Data(),
												   rhs.Size(), workPtr, workSize, lhsOperation, alpha, beta);

				if (allocatedLocally && workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* p = reinterpret_cast<ScalarType*>(workPtr);
					la::routines::Free<ProviderT>(p);
				}
				if (tempHandle)
					la::routines::FreeCsrHandle<ProviderT, ScalarType>(handle);
			}
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	template<SparseMatrixExpression OtherMatT>
	SparseMatrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT, FormatT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Add(
		const OtherMatT& rhs, const ScalarType alpha) const noexcept
	{
		SparseMatrix<ScalarType, ProviderT, FormatT> ret(View());
		ret.AddEqual(rhs, alpha);
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	template<SparseMatrixExpression OtherMatT>
	DerivedT& SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::AddEqual(const OtherMatT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		LA_ASSUME(Rows() == rhs.Rows());
		LA_ASSUME(Cols() == rhs.Cols());
		LA_ASSUME(NonZeroes() == rhs.NonZeroes());
		if (NonZeroes() > 0)
			Values().AddEqual(rhs.Values(), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	DerivedT& SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Scale(const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (NonZeroes() > 0)
			Values().Scale(alpha);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	Matrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(
		const MatrixView<const ScalarType, ProviderT>& rhs, const MatrixOperation lhsOperation, const ScalarType alpha, const ScalarType beta) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		return Multiply(rhs, workBuffer, false, lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	void SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs,
																	 const MatrixOperation lhsOperation, const ScalarType alpha, const ScalarType beta) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		Multiply(out, rhs, workBuffer, false, lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	Matrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(
		const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer, const MatrixOperation lhsOperation, const ScalarType alpha,
		const ScalarType beta) const noexcept
	{
		return Multiply(rhs, workBuffer, false, lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	void SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs,
																	 Vector<ScalarType, ProviderT>& workBuffer, const MatrixOperation lhsOperation, const ScalarType alpha,
																	 const ScalarType beta) const noexcept
	{
		Multiply(out, rhs, workBuffer, false, lhsOperation, alpha, beta);
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	Matrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(
		const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess, const MatrixOperation lhsOperation, const ScalarType alpha,
		const ScalarType beta) const noexcept
	{
		Matrix<ScalarType, ProviderT> ret(lhsOperation == MatrixOperation::None ? Rows() : Cols(), rhs.Cols(), ScalarType(0));
		Multiply(ret, rhs, workBuffer, preprocess, lhsOperation, alpha, beta);
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	void SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs,
																	 Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess, const MatrixOperation lhsOperation,
																	 const ScalarType alpha, const ScalarType beta) const noexcept
	{
		if constexpr (FormatT == SparseFormat::CSC)
		{
			Transposed().Multiply(out, rhs, workBuffer, preprocess, detail::FlipMatrixOperation(lhsOperation), alpha, beta);
			return;
		}
		else
		{
			if constexpr (OnHost<ProviderT>())
			{
				std::uintptr_t workPtr = 0x0;
				std::size_t workSize = 0;
				la::routines::SparseMultiply<ProviderT>(out.Data(), out.Rows(), out.Cols(), out.LeadingDimension(), 0x0, ValuesData(), InnerIndicesData(), OuterPointersData(),
														Rows(), Cols(), rhs.Data(), rhs.Rows(), rhs.Cols(), rhs.LeadingDimension(), workPtr, workSize, preprocess, lhsOperation,
														alpha, beta);
			}
			else
			{
				std::uintptr_t handle = ThirdPartyHandle();
				const bool tempHandle = (handle == 0x0);
				if (tempHandle)
					la::routines::AllocateCsrHandle<ProviderT>(handle, const_cast<ScalarType*>(ValuesData()), const_cast<int*>(InnerIndicesData()),
															   const_cast<int*>(OuterPointersData()), Rows(), Cols(), NonZeroes());

				// NOLINTNEXTLINE
				std::uintptr_t workPtr = reinterpret_cast<std::uintptr_t>(workBuffer.Data());
				std::size_t workSize = workBuffer.PaddedSize() * sizeof(ScalarType);
				const bool allocatedLocally = (workPtr == 0x0);

				la::routines::SparseMultiply<ProviderT>(out.Data(), out.Rows(), out.Cols(), out.LeadingDimension(), handle, ValuesData(), InnerIndicesData(), OuterPointersData(),
														Rows(), Cols(), rhs.Data(), rhs.Rows(), rhs.Cols(), rhs.LeadingDimension(), workPtr, workSize, preprocess, lhsOperation,
														alpha, beta);

				if (allocatedLocally && workPtr != 0x0)
				{
					// NOLINTNEXTLINE
					auto* p = reinterpret_cast<ScalarType*>(workPtr);
					la::routines::Free<ProviderT>(p);
				}
				if (tempHandle)
					la::routines::FreeCsrHandle<ProviderT, ScalarType>(handle);
			}
		}
	}

	template<typename DerivedT, typename T, Provider ProviderT, SparseFormat FormatT>
	template<SparseMatrixExpression OtherMatT>
		requires (std::same_as<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, typename std::remove_cvref_t<OtherMatT>::ScalarType> &&
				  ProviderT == std::remove_cvref_t<OtherMatT>::ProviderValue && OnHost<ProviderT>())
	SparseMatrix<typename SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::ScalarType, ProviderT, SparseFormat::CSR> SparseMatrixBase<DerivedT, T, ProviderT, FormatT>::Multiply(
		const OtherMatT& rhs) const noexcept
	{
		LA_ASSUME(Cols() == rhs.Rows());

		if constexpr (FormatT != SparseFormat::CSR)
		{
			return ConvertFormat<SparseFormat::CSR>().Multiply(rhs);
		}
		else if constexpr (std::remove_cvref_t<OtherMatT>::Format != SparseFormat::CSR)
		{
			return Multiply(rhs.template ConvertFormat<SparseFormat::CSR>());
		}
		else
		{
			const auto prod = la::host::kernel::CsrSpGemm(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), rhs.ValuesData(), rhs.InnerIndicesData(),
														  rhs.OuterPointersData(), rhs.Cols());
			return SparseMatrix<ScalarType, ProviderT, SparseFormat::CSR>(prod.values, prod.innerIndices, prod.outerPointers, Rows(), rhs.Cols());
		}
	}
}	 // namespace la
