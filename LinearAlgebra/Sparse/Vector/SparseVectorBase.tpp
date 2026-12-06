
#pragma once

namespace la
{
	template<typename DerivedT, typename T, MemoryDomain DomainT>
	constexpr SparseVectorView<T, DomainT> SparseVectorBase<DerivedT, T, DomainT>::View() noexcept
		requires IsMutable
	{
		return SparseVectorView<T, DomainT>(ValuesData(), IndicesData(), NonZeroes(), Size());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	constexpr SparseVectorView<const typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseVectorBase<DerivedT, T, DomainT>::View() const noexcept
	{
		return SparseVectorView<const ScalarType, DomainT>(ValuesData(), IndicesData(), NonZeroes(), Size());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	std::vector<typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType> SparseVectorBase<DerivedT, T, DomainT>::Get() const noexcept
	{
		std::vector<ScalarType> ret(Size(), ScalarType(0));
		if (NonZeroes() == 0)
			return ret;

		const auto indices = Indices().Get();
		const auto values = Values().Get();

		for (std::size_t i = 0; i < indices.size(); ++i)
			ret[static_cast<std::size_t>(indices[i])] = values[i];

		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Vector<typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseVectorBase<DerivedT, T, DomainT>::AsDense() const noexcept
	{
		return Vector<ScalarType, DomainT>(Get());
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	void SparseVectorBase<DerivedT, T, DomainT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const std::vector<std::size_t> shape { Size() };
		const auto indices = NonZeroes() > 0 ? Indices().Get() : std::vector<int> {};
		const auto values = NonZeroes() > 0 ? Values().Get() : std::vector<ScalarType> {};
		npypp::SaveCompressed(file.string(), "shape", shape, { shape.size() }, "w");
		npypp::SaveCompressed(file.string(), "indices", indices, { indices.size() }, "a");
		npypp::SaveCompressed(file.string(), "data", values, { values.size() }, "a");
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	Vector<typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseVectorBase<DerivedT, T, DomainT>::Add(const VectorView<const ScalarType, DomainT>& rhs,
																															 const ScalarType alpha) const noexcept
	{
		LA_ASSUME(rhs.Size() == Size());
		Vector<ScalarType, DomainT> ret(rhs);
		if (NonZeroes() > 0)
		{
			if constexpr (OnHost<DomainT>())
				la::host::kernel::SparseAxpy(ret.Data(), ValuesData(), IndicesData(), NonZeroes(), alpha);
			else
				LA_CUDA_CHECK(la::routines::cuda::SparseAddEqual(ret.Data(), ret.Size(), ValuesData(), IndicesData(), NonZeroes(), alpha));
		}
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	template<SparseVectorExpression OtherVecT>
	SparseVector<typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType, DomainT> SparseVectorBase<DerivedT, T, DomainT>::Add(const OtherVecT& rhs, const ScalarType alpha) const noexcept
	{
		SparseVector<ScalarType, DomainT> ret(View());
		ret.AddEqual(rhs, alpha);
		return ret;
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	template<SparseVectorExpression OtherVecT>
	DerivedT& SparseVectorBase<DerivedT, T, DomainT>::AddEqual(const OtherVecT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		LA_ASSUME(Size() == rhs.Size());
		LA_ASSUME(NonZeroes() == rhs.NonZeroes());
		if (NonZeroes() > 0)
			Values().AddEqual(rhs.Values(), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	DerivedT& SparseVectorBase<DerivedT, T, DomainT>::Scale(const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (NonZeroes() > 0)
			Values().Scale(alpha);
		return Self();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType SparseVectorBase<DerivedT, T, DomainT>::EuclideanNorm() const noexcept
	{
		if (NonZeroes() == 0)
			return ScalarType(0);
		return Values().EuclideanNorm();
	}

	template<typename DerivedT, typename T, MemoryDomain DomainT>
	typename SparseVectorBase<DerivedT, T, DomainT>::ScalarType SparseVectorBase<DerivedT, T, DomainT>::AbsoluteMaximum() const noexcept
	{
		if (NonZeroes() == 0)
			return ScalarType(0);
		return Values().AbsoluteMaximum();
	}
}	 // namespace la
