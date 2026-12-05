#pragma once

namespace la
{
	template<typename DerivedT, typename T, Provider ProviderT>
	constexpr SparseTensorView<T, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::View() noexcept
		requires IsMutable
	{
		return SparseTensorView<T, ProviderT>(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), Slices(), NonZeroes());
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	constexpr SparseTensorView<const typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::View() const noexcept
	{
		return SparseTensorView<const ScalarType, ProviderT>(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), Slices(), NonZeroes());
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	constexpr SparseMatrixView<T, ProviderT, SparseFormat::CSR> SparseTensorBase<DerivedT, T, ProviderT>::Slice(const std::size_t slice) noexcept
		requires IsMutable
	{
		LA_ASSUME(slice < Matrices());
		const std::size_t nnzPerCube = NonZeroes() / Matrices();
		return SparseMatrixView<T, ProviderT, SparseFormat::CSR>(ValuesData() + slice * nnzPerCube, InnerIndicesData() + slice * nnzPerCube,
																 OuterPointersData() + slice * (Rows() + 1), Rows(), Cols(), nnzPerCube);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	constexpr SparseMatrixView<const typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT, SparseFormat::CSR>
	SparseTensorBase<DerivedT, T, ProviderT>::Slice(const std::size_t slice) const noexcept
	{
		LA_ASSUME(slice < Matrices());
		const std::size_t nnzPerCube = NonZeroes() / Matrices();
		return SparseMatrixView<const ScalarType, ProviderT, SparseFormat::CSR>(ValuesData() + slice * nnzPerCube, InnerIndicesData() + slice * nnzPerCube,
																				OuterPointersData() + slice * (Rows() + 1), Rows(), Cols(), nnzPerCube);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Matrix<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedDot(
		const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		Matrix<ScalarType, ProviderT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedDot(Matrix<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(out.Cols() == rhs.Cols());
		LA_ASSUME(Matrices() == rhs.Cols());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);
		la::routines::BatchedSparseDot<ProviderT>(out.Data(), out.LeadingDimension(), out.Rows(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(),
												  NonZeroes() / Matrices(), Matrices(), rhs.Data(), rhs.LeadingDimension(), rhs.Rows(), Rows() + 1, NonZeroes() / Matrices(),
												  rhs.Rows(), MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Matrix<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedDot(
		const VectorView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		Matrix<ScalarType, ProviderT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedDot(Matrix<ScalarType, ProviderT>& out, const VectorView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(out.Cols() == Matrices());
		LA_ASSUME(rhs.IsContiguous());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);
		la::routines::BatchedSparseDot<ProviderT>(out.Data(), out.LeadingDimension(), out.Rows(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(),
												  NonZeroes() / Matrices(), Matrices(), rhs.Data(), rhs.Size(), rhs.Size(), Rows() + 1, NonZeroes() / Matrices(), 0,
												  MatrixOperation::None, ScalarType(1), ScalarType(0));
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(
		const CubeView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		return BatchedMultiply(rhs, workBuffer);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(Cube<ScalarType, ProviderT>& out, const CubeView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(
		const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(Cube<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		Vector<ScalarType, ProviderT> workBuffer;
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(
		const CubeView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer) const noexcept
	{
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(Cube<ScalarType, ProviderT>& out, const CubeView<const ScalarType, ProviderT>& rhs,
																   Vector<ScalarType, ProviderT>& workBuffer) const noexcept
	{
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(
		const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer) const noexcept
	{
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(Cube<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs,
																   Vector<ScalarType, ProviderT>& workBuffer) const noexcept
	{
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(
		const CubeView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		Cube<ScalarType, ProviderT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs, workBuffer, preprocess);
		return out;
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(Cube<ScalarType, ProviderT>& out, const CubeView<const ScalarType, ProviderT>& rhs,
																   Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(Cols() == rhs.Rows());
		LA_ASSUME(out.Cols() == rhs.Cols());
		LA_ASSUME(rhs.Matrices() == Matrices());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);

		if constexpr (OnHost<ProviderT>())
		{
			std::uintptr_t workPtr = 0x0;
			std::size_t workSize = 0;
			la::routines::BatchedSparseMultiply<ProviderT>(out.Data(), out.Rows(), out.Cols(), out.StrideCol(), out.StrideSlice(), out.Slices(), 0x0, ValuesData(),
														   InnerIndicesData(), OuterPointersData(), Rows(), Cols(), rhs.Data(), rhs.Rows(), rhs.Cols(), rhs.StrideCol(),
														   rhs.StrideSlice(), rhs.Slices(), workPtr, workSize, preprocess, Rows() + 1, NonZeroes() / Matrices(),
														   MatrixOperation::None, ScalarType(1), ScalarType(0));
		}
		else
		{
			std::uintptr_t handle = ThirdPartyHandle();
			const bool tempHandle = (handle == 0x0);
			if (tempHandle)
				la::routines::AllocateCsrHandle<ProviderT>(handle, const_cast<ScalarType*>(ValuesData()), const_cast<int*>(InnerIndicesData()),
														   const_cast<int*>(OuterPointersData()), Rows(), Cols(), NonZeroes() / Matrices());

			// NOLINTNEXTLINE
			std::uintptr_t workPtr = reinterpret_cast<std::uintptr_t>(workBuffer.Data());
			std::size_t workSize = workBuffer.PaddedSize() * sizeof(ScalarType);
			const bool allocatedLocally = (workPtr == 0x0);

			la::routines::BatchedSparseMultiply<ProviderT>(out.Data(), out.Rows(), out.Cols(), out.StrideCol(), out.StrideSlice(), out.Slices(), handle, ValuesData(),
														   InnerIndicesData(), OuterPointersData(), Rows(), Cols(), rhs.Data(), rhs.Rows(), rhs.Cols(), rhs.StrideCol(),
														   rhs.StrideSlice(), rhs.Slices(), workPtr, workSize, preprocess, Rows() + 1, NonZeroes() / Matrices(),
														   MatrixOperation::None, ScalarType(1), ScalarType(0));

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

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(
		const MatrixView<const ScalarType, ProviderT>& rhs, Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		Cube<ScalarType, ProviderT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs, workBuffer, preprocess);
		return out;
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::BatchedMultiply(Cube<ScalarType, ProviderT>& out, const MatrixView<const ScalarType, ProviderT>& rhs,
																   Vector<ScalarType, ProviderT>& workBuffer, const bool preprocess) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(Cols() == rhs.Rows());
		LA_ASSUME(out.Cols() == rhs.Cols());
		LA_ASSUME(out.Matrices() == Matrices());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);

		if constexpr (OnHost<ProviderT>())
		{
			std::uintptr_t workPtr = 0x0;
			std::size_t workSize = 0;
			la::routines::BatchedSparseMultiply<ProviderT>(out.Data(), out.Rows(), out.Cols(), out.StrideCol(), out.StrideSlice(), out.Slices(), 0x0, ValuesData(),
														   InnerIndicesData(), OuterPointersData(), Rows(), Cols(), rhs.Data(), rhs.Rows(), rhs.Cols(), rhs.LeadingDimension(), 0,
														   1, workPtr, workSize, preprocess, Rows() + 1, NonZeroes() / Matrices(), MatrixOperation::None, ScalarType(1),
														   ScalarType(0));
		}
		else
		{
			std::uintptr_t handle = ThirdPartyHandle();
			const bool tempHandle = (handle == 0x0);
			if (tempHandle)
				la::routines::AllocateCsrHandle<ProviderT>(handle, const_cast<ScalarType*>(ValuesData()), const_cast<int*>(InnerIndicesData()),
														   const_cast<int*>(OuterPointersData()), Rows(), Cols(), NonZeroes() / Matrices());

			// NOLINTNEXTLINE
			std::uintptr_t workPtr = reinterpret_cast<std::uintptr_t>(workBuffer.Data());
			std::size_t workSize = workBuffer.PaddedSize() * sizeof(ScalarType);
			const bool allocatedLocally = (workPtr == 0x0);

			la::routines::BatchedSparseMultiply<ProviderT>(out.Data(), out.Rows(), out.Cols(), out.StrideCol(), out.StrideSlice(), out.Slices(), handle, ValuesData(),
														   InnerIndicesData(), OuterPointersData(), Rows(), Cols(), rhs.Data(), rhs.Rows(), rhs.Cols(), rhs.LeadingDimension(), 0,
														   1, workPtr, workSize, preprocess, Rows() + 1, NonZeroes() / Matrices(), MatrixOperation::None, ScalarType(1),
														   ScalarType(0));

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

	template<typename DerivedT, typename T, Provider ProviderT>
	Cube<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::operator*(
		const CubeView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		return BatchedMultiply(rhs);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Matrix<typename SparseTensorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseTensorBase<DerivedT, T, ProviderT>::operator*(
		const MatrixView<const ScalarType, ProviderT>& rhs) const noexcept
	{
		return BatchedDot(rhs);
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseTensorBase<DerivedT, T, ProviderT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const std::vector<std::size_t> shape { Rows(), Cols(), Slices() };
		std::vector<int> indptr;
		std::vector<int> indices;
		std::vector<ScalarType> values;
		if (Rows() > 0 && Slices() > 0)
		{
			const VectorView<const int, ProviderT> indptrView(OuterPointersData(), (Rows() + 1) * Slices(), 1);
			indptr = indptrView.Get();
		}
		if (NonZeroes() > 0)
		{
			const VectorView<const int, ProviderT> idxView(InnerIndicesData(), NonZeroes(), 1);
			const VectorView<const ScalarType, ProviderT> valView(ValuesData(), NonZeroes(), 1);
			indices = idxView.Get();
			values = valView.Get();
		}
		npypp::SaveCompressed(file.string(), "shape", shape, { shape.size() }, "w");
		npypp::SaveCompressed(file.string(), "indptr", indptr, { indptr.size() }, "a");
		npypp::SaveCompressed(file.string(), "indices", indices, { indices.size() }, "a");
		npypp::SaveCompressed(file.string(), "data", values, { values.size() }, "a");
	}
}	 // namespace la
