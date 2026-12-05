#pragma once

namespace la
{
	template<typename DerivedT, typename T, MemoryDomain DomainT>
	constexpr SparseTensorView<T, DomainT> SparseTensorBase<DerivedT, T, DomainT>::View() noexcept
		requires IsMutable
	{
		return SparseTensorView<T, DomainT>(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), Slices(), NonZeroes());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	constexpr SparseTensorView<const typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::View() const noexcept
	{
		return SparseTensorView<const ScalarType, DomainT>(ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(), Slices(), NonZeroes());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	constexpr SparseMatrixView<T, DomainT, SparseFormat::CSR> SparseTensorBase<DerivedT, T, DomainT>::Slice(const std::size_t slice) noexcept
		requires IsMutable
	{
		LA_ASSUME(slice < Matrices());
		const std::size_t nnzPerCube = NonZeroes() / Matrices();
		return SparseMatrixView<T, DomainT, SparseFormat::CSR>(ValuesData() + slice * nnzPerCube, InnerIndicesData() + slice * nnzPerCube,
																 OuterPointersData() + slice * (Rows() + 1), Rows(), Cols(), nnzPerCube);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	constexpr SparseMatrixView<const typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT, SparseFormat::CSR>
	SparseTensorBase<DerivedT, T, DomainT>::Slice(const std::size_t slice) const noexcept
	{
		LA_ASSUME(slice < Matrices());
		const std::size_t nnzPerCube = NonZeroes() / Matrices();
		return SparseMatrixView<const ScalarType, DomainT, SparseFormat::CSR>(ValuesData() + slice * nnzPerCube, InnerIndicesData() + slice * nnzPerCube,
																				OuterPointersData() + slice * (Rows() + 1), Rows(), Cols(), nnzPerCube);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Matrix<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedDot(
		const MatrixView<const ScalarType, DomainT>& rhs) const noexcept
	{
		Matrix<ScalarType, DomainT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedDot(Matrix<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(out.Cols() == rhs.Cols());
		LA_ASSUME(Matrices() == rhs.Cols());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);
		if constexpr (OnHost<DomainT>())
			la::host::kernel::BatchedCsrSpMv(out.Data(), out.LeadingDimension(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(),
														  Matrices(), rhs.Data(), rhs.LeadingDimension(), Rows() + 1, NonZeroes() / Matrices(), rhs.Rows(),
														  MatrixOperation::None, ScalarType(1), ScalarType(0));
		else
			LA_CUDA_CHECK(la::routines::cuda::BatchedSparseDot(out.Data(), out.LeadingDimension(), out.Rows(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(),
															Cols(), NonZeroes() / Matrices(), Matrices(), rhs.Data(), rhs.LeadingDimension(), rhs.Rows(), Rows() + 1,
															NonZeroes() / Matrices(), rhs.Rows(), MatrixOperation::None, ScalarType(1), ScalarType(0)));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Matrix<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedDot(
		const VectorView<const ScalarType, DomainT>& rhs) const noexcept
	{
		Matrix<ScalarType, DomainT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedDot(Matrix<ScalarType, DomainT>& out, const VectorView<const ScalarType, DomainT>& rhs) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(out.Cols() == Matrices());
		LA_ASSUME(rhs.IsContiguous());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);
		if constexpr (OnHost<DomainT>())
			la::host::kernel::BatchedCsrSpMv(out.Data(), out.LeadingDimension(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(), Cols(),
														  Matrices(), rhs.Data(), rhs.Size(), Rows() + 1, NonZeroes() / Matrices(), 0, MatrixOperation::None, ScalarType(1),
														  ScalarType(0));
		else
			LA_CUDA_CHECK(la::routines::cuda::BatchedSparseDot(out.Data(), out.LeadingDimension(), out.Rows(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(),
															Cols(), NonZeroes() / Matrices(), Matrices(), rhs.Data(), rhs.Size(), rhs.Size(), Rows() + 1,
															NonZeroes() / Matrices(), 0, MatrixOperation::None, ScalarType(1), ScalarType(0)));
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(
		const CubeView<const ScalarType, DomainT>& rhs) const noexcept
	{
		Vector<ScalarType, DomainT> workBuffer;
		return BatchedMultiply(rhs, workBuffer);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(Cube<ScalarType, DomainT>& out, const CubeView<const ScalarType, DomainT>& rhs) const noexcept
	{
		Vector<ScalarType, DomainT> workBuffer;
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(
		const MatrixView<const ScalarType, DomainT>& rhs) const noexcept
	{
		Vector<ScalarType, DomainT> workBuffer;
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(Cube<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs) const noexcept
	{
		Vector<ScalarType, DomainT> workBuffer;
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(
		const CubeView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer) const noexcept
	{
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(Cube<ScalarType, DomainT>& out, const CubeView<const ScalarType, DomainT>& rhs,
																   Vector<ScalarType, DomainT>& workBuffer) const noexcept
	{
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(
		const MatrixView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer) const noexcept
	{
		return BatchedMultiply(rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(Cube<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs,
																   Vector<ScalarType, DomainT>& workBuffer) const noexcept
	{
		BatchedMultiply(out, rhs, workBuffer, false);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(
		const CubeView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer, const bool preprocess) const noexcept
	{
		Cube<ScalarType, DomainT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs, workBuffer, preprocess);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(Cube<ScalarType, DomainT>& out, const CubeView<const ScalarType, DomainT>& rhs,
																   Vector<ScalarType, DomainT>& workBuffer, const bool preprocess) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(Cols() == rhs.Rows());
		LA_ASSUME(out.Cols() == rhs.Cols());
		LA_ASSUME(rhs.Matrices() == Matrices());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);

		if constexpr (OnHost<DomainT>())
		{
			la::host::kernel::BatchedCsrSpMm(out.Data(), out.StrideCol(), out.StrideSlice(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(),
															   Cols(), out.Slices(), rhs.Data(), rhs.StrideCol(), rhs.StrideSlice(), rhs.Cols(), Rows() + 1,
															   NonZeroes() / Matrices(), MatrixOperation::None, ScalarType(1), ScalarType(0));
		}
		else
		{
			std::uintptr_t handle = ThirdPartyHandle();
			const bool tempHandle = (handle == 0x0);
			if (tempHandle)
				LA_CUDA_CHECK(la::routines::cuda::AllocateCsrHandle(handle, const_cast<ScalarType*>(ValuesData()), const_cast<int*>(InnerIndicesData()),
																  const_cast<int*>(OuterPointersData()), Rows(), Cols(), NonZeroes() / Matrices()));

			// NOLINTNEXTLINE
			std::uintptr_t workPtr = reinterpret_cast<std::uintptr_t>(workBuffer.Data());
			std::size_t workSize = workBuffer.PaddedSize() * sizeof(ScalarType);
			const bool allocatedLocally = (workPtr == 0x0);

			LA_CUDA_CHECK(la::routines::cuda::BatchedSparseMultiply(out.Data(), out.Rows(), out.Cols(), out.StrideCol(), out.Slices(), handle, rhs.Data(),
																 rhs.Rows(), rhs.Cols(), rhs.StrideCol(), rhs.Slices(), workPtr, workSize, preprocess, Rows() + 1,
																 NonZeroes() / Matrices(), rhs.StrideSlice(), MatrixOperation::None, ScalarType(1), ScalarType(0)));

			if (allocatedLocally && workPtr != 0x0)
			{
				// NOLINTNEXTLINE
				auto* p = reinterpret_cast<ScalarType*>(workPtr);
				la::routines::cuda::Free(p);
			}
			if (tempHandle)
				LA_CUDA_CHECK(la::routines::cuda::FreeCsrHandle<ScalarType>(handle));
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(
		const MatrixView<const ScalarType, DomainT>& rhs, Vector<ScalarType, DomainT>& workBuffer, const bool preprocess) const noexcept
	{
		Cube<ScalarType, DomainT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs, workBuffer, preprocess);
		return out;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::BatchedMultiply(Cube<ScalarType, DomainT>& out, const MatrixView<const ScalarType, DomainT>& rhs,
																   Vector<ScalarType, DomainT>& workBuffer, const bool preprocess) const noexcept
	{
		LA_ASSUME(out.Rows() == Rows());
		LA_ASSUME(Cols() == rhs.Rows());
		LA_ASSUME(out.Cols() == rhs.Cols());
		LA_ASSUME(out.Matrices() == Matrices());
		LA_ASSUME(Matrices() > 0);
		LA_ASSUME(NonZeroes() % Matrices() == 0);

		if constexpr (OnHost<DomainT>())
		{
			la::host::kernel::BatchedCsrSpMm(out.Data(), out.StrideCol(), out.StrideSlice(), ValuesData(), InnerIndicesData(), OuterPointersData(), Rows(),
															   Cols(), out.Slices(), rhs.Data(), rhs.LeadingDimension(), 0, rhs.Cols(), Rows() + 1, NonZeroes() / Matrices(),
															   MatrixOperation::None, ScalarType(1), ScalarType(0));
		}
		else
		{
			std::uintptr_t handle = ThirdPartyHandle();
			const bool tempHandle = (handle == 0x0);
			if (tempHandle)
				LA_CUDA_CHECK(la::routines::cuda::AllocateCsrHandle(handle, const_cast<ScalarType*>(ValuesData()), const_cast<int*>(InnerIndicesData()),
																  const_cast<int*>(OuterPointersData()), Rows(), Cols(), NonZeroes() / Matrices()));

			// NOLINTNEXTLINE
			std::uintptr_t workPtr = reinterpret_cast<std::uintptr_t>(workBuffer.Data());
			std::size_t workSize = workBuffer.PaddedSize() * sizeof(ScalarType);
			const bool allocatedLocally = (workPtr == 0x0);

			LA_CUDA_CHECK(la::routines::cuda::BatchedSparseMultiply(out.Data(), out.Rows(), out.Cols(), out.StrideCol(), out.Slices(), handle, rhs.Data(),
																 rhs.Rows(), rhs.Cols(), rhs.LeadingDimension(), 1, workPtr, workSize, preprocess, Rows() + 1,
																 NonZeroes() / Matrices(), 0, MatrixOperation::None, ScalarType(1), ScalarType(0)));

			if (allocatedLocally && workPtr != 0x0)
			{
				// NOLINTNEXTLINE
				auto* p = reinterpret_cast<ScalarType*>(workPtr);
				la::routines::cuda::Free(p);
			}
			if (tempHandle)
				LA_CUDA_CHECK(la::routines::cuda::FreeCsrHandle<ScalarType>(handle));
		}
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Cube<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::operator*(
		const CubeView<const ScalarType, DomainT>& rhs) const noexcept
	{
		return BatchedMultiply(rhs);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Matrix<typename SparseTensorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseTensorBase<DerivedT, T, DomainT>::operator*(
		const MatrixView<const ScalarType, DomainT>& rhs) const noexcept
	{
		return BatchedDot(rhs);
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseTensorBase<DerivedT, T, DomainT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const std::vector<std::size_t> shape { Rows(), Cols(), Slices() };
		std::vector<int> indptr;
		std::vector<int> indices;
		std::vector<ScalarType> values;
		if (Rows() > 0 && Slices() > 0)
		{
			const VectorView<const int, DomainT> indptrView(OuterPointersData(), (Rows() + 1) * Slices(), 1);
			indptr = indptrView.Get();
		}
		if (NonZeroes() > 0)
		{
			const VectorView<const int, DomainT> idxView(InnerIndicesData(), NonZeroes(), 1);
			const VectorView<const ScalarType, DomainT> valView(ValuesData(), NonZeroes(), 1);
			indices = idxView.Get();
			values = valView.Get();
		}
		npypp::SaveCompressed(file.string(), "shape", shape, { shape.size() }, "w");
		npypp::SaveCompressed(file.string(), "indptr", indptr, { indptr.size() }, "a");
		npypp::SaveCompressed(file.string(), "indices", indices, { indices.size() }, "a");
		npypp::SaveCompressed(file.string(), "data", values, { values.size() }, "a");
	}
}	 // namespace la
