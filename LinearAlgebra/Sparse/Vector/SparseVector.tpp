#pragma once

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

namespace la
{
	template<typename T, Provider ProviderT>
	void SparseVector<T, ProviderT>::Release() noexcept
	{
		if (_values != nullptr)
			la::routines::Free<ProviderT>(_values);
		if (_indices != nullptr)
			la::routines::Free<ProviderT>(_indices);
		_nnz = 0;
		_denseSize = 0;
	}

	template<typename T, Provider ProviderT>
	void SparseVector<T, ProviderT>::AllocateAndCopyFrom(const SparseVectorView<const T, ProviderT>& rhs) noexcept
	{
		_denseSize = rhs.Size();
		_nnz = rhs.NonZeroes();
		if (_nnz == 0)
			return;

		la::routines::Alloc<ProviderT>(_indices, _nnz);
		la::routines::Alloc<ProviderT>(_values, _nnz);
		la::routines::Copy<ProviderT>(_values, rhs.ValuesData(), _nnz);
		la::routines::Copy<ProviderT>(_indices, rhs.IndicesData(), _nnz);
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(const std::vector<SparseKeyValuePair>& keyValuePairs, const std::size_t denseSize) noexcept : _denseSize(denseSize)
	{
		if (keyValuePairs.empty())
			return;

		std::vector<SparseKeyValuePair> sorted = keyValuePairs;
		std::sort(sorted.begin(), sorted.end(), [](const SparseKeyValuePair& a, const SparseKeyValuePair& b) noexcept { return a.denseIndex < b.denseIndex; });

		std::vector<int> indices;
		std::vector<T> values;
		indices.reserve(sorted.size());
		values.reserve(sorted.size());

		for (const auto& kv : sorted)
		{
			LA_ASSUME(kv.denseIndex < denseSize);
			if (!indices.empty() && static_cast<std::size_t>(indices.back()) == kv.denseIndex)
				values.back() += kv.value;
			else
			{
				indices.push_back(static_cast<int>(kv.denseIndex));
				values.push_back(kv.value);
			}
		}

		_nnz = values.size();
		la::routines::Alloc<ProviderT>(_indices, _nnz);
		la::routines::Copy<ProviderT>(_indices, indices.data(), _nnz);

		la::routines::Alloc<ProviderT>(_values, _nnz);
		la::routines::Copy<ProviderT>(_values, values.data(), _nnz);
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(const SparseVectorView<const T, ProviderT>& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs);
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(const SparseVector& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs.View());
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(SparseVector&& rhs) noexcept : _denseSize(rhs._denseSize), _nnz(rhs._nnz), _values(rhs._values), _indices(rhs._indices)
	{
		rhs._denseSize = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._indices = nullptr;
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>& SparseVector<T, ProviderT>::operator=(const SparseVector& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		if (_nnz != rhs.NonZeroes())
		{
			Release();
			AllocateAndCopyFrom(rhs.View());
			return *this;
		}

		_denseSize = rhs._denseSize;
		if (_nnz > 0)
		{
			la::routines::Copy<ProviderT>(_values, rhs._values, _nnz);
			la::routines::Copy<ProviderT>(_indices, rhs._indices, _nnz);
		}
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>& SparseVector<T, ProviderT>::operator=(SparseVector&& rhs) noexcept
	{
		if (this == &rhs)
			return *this;

		Release();
		_denseSize = rhs._denseSize;
		_nnz = rhs._nnz;
		_values = rhs._values;
		_indices = rhs._indices;
		rhs._denseSize = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._indices = nullptr;
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::~SparseVector() noexcept
	{
		Release();
	}

	template<typename T, Provider ProviderT>
	void SparseVector<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file) noexcept
	{
		const auto shape = npypp::LoadCompressedFull<std::size_t>(file.string(), "shape").data;
		LA_ASSUME(shape.size() == 1);
		const auto indices = npypp::LoadCompressedFull<int>(file.string(), "indices").data;
		const auto values = npypp::LoadCompressedFull<T>(file.string(), "data").data;
		LA_ASSUME(indices.size() == values.size());

		std::vector<SparseKeyValuePair> pairs;
		pairs.reserve(values.size());
		for (std::size_t i = 0; i < values.size(); ++i)
			pairs.emplace_back(static_cast<std::size_t>(indices[i]), values[i]);

		*this = SparseVector<T, ProviderT>(pairs, shape[0]);
	}

	template<SparseVectorExpression SparseVecT, VectorExpression DenseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator+(const SparseVecT& lhs, const DenseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		return lhs.Add(rhs, ScalarType(1));
	}

	template<VectorExpression DenseVecT, SparseVectorExpression SparseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator+(const DenseVecT& lhs, const SparseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		return rhs.Add(lhs, ScalarType(1));
	}

	template<SparseVectorExpression SparseVecT, VectorExpression DenseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator-(const SparseVecT& lhs, const DenseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		using ProviderT = std::remove_cvref_t<SparseVecT>;
		Vector<ScalarType, ProviderT::ProviderValue> ret(rhs);
		ret.Scale(ScalarType(-1));
		if (lhs.NonZeroes() > 0)
			la::routines::SparseAddEqual<ProviderT::ProviderValue>(ret.Data(), ret.Size(), lhs.ValuesData(), lhs.IndicesData(), lhs.NonZeroes(), ScalarType(1));
		return ret;
	}

	template<VectorExpression DenseVecT, SparseVectorExpression SparseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::ProviderValue> operator-(const DenseVecT& lhs, const SparseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		return rhs.Add(lhs, ScalarType(-1));
	}

	template<SparseVectorExpression LhsVecT, SparseVectorExpression RhsVecT>
	SparseVector<typename std::remove_cvref_t<LhsVecT>::ScalarType, std::remove_cvref_t<LhsVecT>::ProviderValue> operator+(const LhsVecT& lhs, const RhsVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<LhsVecT>::ScalarType;
		return lhs.Add(rhs, ScalarType(1));
	}
}	 // namespace la
