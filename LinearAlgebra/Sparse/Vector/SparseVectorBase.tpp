
#pragma once

namespace la
{
	template<typename DerivedT, typename T, Provider ProviderT>
	constexpr SparseVectorView<T, ProviderT> SparseVectorBase<DerivedT, T, ProviderT>::View() noexcept
		requires IsMutable
	{
		return SparseVectorView<T, ProviderT>(ValuesData(), IndicesData(), NonZeroes(), Size());
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	constexpr SparseVectorView<const typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseVectorBase<DerivedT, T, ProviderT>::View() const noexcept
	{
		return SparseVectorView<const ScalarType, ProviderT>(ValuesData(), IndicesData(), NonZeroes(), Size());
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	std::vector<typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType> SparseVectorBase<DerivedT, T, ProviderT>::Get() const noexcept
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

	template<typename DerivedT, typename T, Provider ProviderT>
	Vector<typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseVectorBase<DerivedT, T, ProviderT>::AsDense() const noexcept
	{
		return Vector<ScalarType, ProviderT>(Get());
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	void SparseVectorBase<DerivedT, T, ProviderT>::ToBinaryFile(const std::filesystem::path& file) const noexcept
	{
		const std::vector<std::size_t> shape { Size() };
		const auto indices = NonZeroes() > 0 ? Indices().Get() : std::vector<int> {};
		const auto values = NonZeroes() > 0 ? Values().Get() : std::vector<ScalarType> {};
		npypp::SaveCompressed(file.string(), "shape", shape, { shape.size() }, "w");
		npypp::SaveCompressed(file.string(), "indices", indices, { indices.size() }, "a");
		npypp::SaveCompressed(file.string(), "data", values, { values.size() }, "a");
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	Vector<typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseVectorBase<DerivedT, T, ProviderT>::Add(
		const VectorView<const ScalarType, ProviderT>& rhs, const ScalarType alpha) const noexcept
	{
		LA_ASSUME(rhs.Size() == Size());
		Vector<ScalarType, ProviderT> ret(rhs);
		if (NonZeroes() > 0)
			la::routines::SparseAddEqual<ProviderT>(ret.Data(), ret.Size(), ValuesData(), IndicesData(), NonZeroes(), alpha);
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	template<SparseVectorExpression OtherVecT>
	SparseVector<typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType, ProviderT> SparseVectorBase<DerivedT, T, ProviderT>::Add(
		const OtherVecT& rhs, const ScalarType alpha) const noexcept
	{
		SparseVector<ScalarType, ProviderT> ret(View());
		ret.AddEqual(rhs, alpha);
		return ret;
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	template<SparseVectorExpression OtherVecT>
	DerivedT& SparseVectorBase<DerivedT, T, ProviderT>::AddEqual(const OtherVecT& rhs, const ScalarType alpha) noexcept
		requires IsMutable
	{
		LA_ASSUME(Size() == rhs.Size());
		LA_ASSUME(NonZeroes() == rhs.NonZeroes());
		if (NonZeroes() > 0)
			Values().AddEqual(rhs.Values(), alpha);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	DerivedT& SparseVectorBase<DerivedT, T, ProviderT>::Scale(const ScalarType alpha) noexcept
		requires IsMutable
	{
		if (NonZeroes() > 0)
			Values().Scale(alpha);
		return Self();
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType SparseVectorBase<DerivedT, T, ProviderT>::EuclideanNorm() const noexcept
	{
		if (NonZeroes() == 0)
			return ScalarType(0);
		return Values().EuclideanNorm();
	}

	template<typename DerivedT, typename T, Provider ProviderT>
	typename SparseVectorBase<DerivedT, T, ProviderT>::ScalarType SparseVectorBase<DerivedT, T, ProviderT>::AbsoluteMaximum() const noexcept
	{
		if (NonZeroes() == 0)
			return ScalarType(0);
		return Values().AbsoluteMaximum();
	}
}	 // namespace la
