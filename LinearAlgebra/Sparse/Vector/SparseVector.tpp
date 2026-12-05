#pragma once

#include <algorithm>
#include <cassert>
#include <utility>
#include <vector>

namespace la
{
	template<typename T, MemoryDomain DomainT>
	void SparseVector<T, DomainT>::Release() noexcept
	{
		if (_values != nullptr)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::Free(_values);
			else
				la::routines::cuda::Free(_values);
		}
		if (_indices != nullptr)
		{
			if constexpr (OnHost<DomainT>())
				la::routines::host::Free(_indices);
			else
				la::routines::cuda::Free(_indices);
		}
		_nnz = 0;
		_denseSize = 0;
	}

	template<typename T, MemoryDomain DomainT>
	void SparseVector<T, DomainT>::AllocateAndCopyFrom(const SparseVectorView<const T, DomainT>& rhs) noexcept
	{
		_denseSize = rhs.Size();
		_nnz = rhs.NonZeroes();
		if (_nnz == 0)
			return;

		if constexpr (OnHost<DomainT>())
		{
			la::routines::host::Alloc(_indices, _nnz);
			la::routines::host::Alloc(_values, _nnz);
			la::host::kernel::Copy(_values, rhs.ValuesData(), _nnz);
			la::host::kernel::Copy(_indices, rhs.IndicesData(), _nnz);
		}
		else
		{
			la::routines::cuda::Alloc(_indices, _nnz);
			la::routines::cuda::Alloc(_values, _nnz);
			LA_CUDA_CHECK(la::routines::cuda::Copy(_values, rhs.ValuesData(), _nnz));
			LA_CUDA_CHECK(la::routines::cuda::Copy(_indices, rhs.IndicesData(), _nnz));
		}
	}

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>::SparseVector(const std::vector<SparseKeyValuePair>& keyValuePairs, const std::size_t denseSize) noexcept : _denseSize(denseSize)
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
		if constexpr (OnHost<DomainT>())
		{
			la::routines::host::Alloc(_indices, _nnz);
			la::host::kernel::Copy(_indices, indices.data(), _nnz);
			la::routines::host::Alloc(_values, _nnz);
			la::host::kernel::Copy(_values, values.data(), _nnz);
		}
		else
		{
			la::routines::cuda::Alloc(_indices, _nnz);
			LA_CUDA_CHECK(la::routines::cuda::Copy(_indices, indices.data(), _nnz));
			la::routines::cuda::Alloc(_values, _nnz);
			LA_CUDA_CHECK(la::routines::cuda::Copy(_values, values.data(), _nnz));
		}
	}

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>::SparseVector(const SparseVectorView<const T, DomainT>& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs);
	}

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>::SparseVector(const SparseVector& rhs) noexcept
	{
		AllocateAndCopyFrom(rhs.View());
	}

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>::SparseVector(SparseVector&& rhs) noexcept : _denseSize(rhs._denseSize), _nnz(rhs._nnz), _values(rhs._values), _indices(rhs._indices)
	{
		rhs._denseSize = 0;
		rhs._nnz = 0;
		rhs._values = nullptr;
		rhs._indices = nullptr;
	}

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>& SparseVector<T, DomainT>::operator=(const SparseVector& rhs) noexcept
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
			if constexpr (OnHost<DomainT>())
			{
				la::host::kernel::Copy(_values, rhs._values, _nnz);
				la::host::kernel::Copy(_indices, rhs._indices, _nnz);
			}
			else
			{
				LA_CUDA_CHECK(la::routines::cuda::Copy(_values, rhs._values, _nnz));
				LA_CUDA_CHECK(la::routines::cuda::Copy(_indices, rhs._indices, _nnz));
			}
		}
		return *this;
	}

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>& SparseVector<T, DomainT>::operator=(SparseVector&& rhs) noexcept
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

	template<typename T, MemoryDomain DomainT>
	SparseVector<T, DomainT>::~SparseVector() noexcept
	{
		Release();
	}

	template<typename T, MemoryDomain DomainT>
	void SparseVector<T, DomainT>::FromBinaryFile(const std::filesystem::path& file) noexcept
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

		*this = SparseVector<T, DomainT>(pairs, shape[0]);
	}

	template<SparseVectorExpression SparseVecT, VectorExpression DenseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::DomainValue> operator+(const SparseVecT& lhs, const DenseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		return lhs.Add(rhs, ScalarType(1));
	}

	template<VectorExpression DenseVecT, SparseVectorExpression SparseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::DomainValue> operator+(const DenseVecT& lhs, const SparseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		return rhs.Add(lhs, ScalarType(1));
	}

	template<SparseVectorExpression SparseVecT, VectorExpression DenseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::DomainValue> operator-(const SparseVecT& lhs, const DenseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		using DomainT = std::remove_cvref_t<SparseVecT>;
		Vector<ScalarType, DomainT::DomainValue> ret(rhs);
		ret.Scale(ScalarType(-1));
		if (lhs.NonZeroes() > 0)
		{
			if constexpr (OnHost<DomainT::DomainValue>())
				la::host::kernel::SparseAxpy(ret.Data(), lhs.ValuesData(), lhs.IndicesData(), lhs.NonZeroes(), ScalarType(1));
			else
				LA_CUDA_CHECK(la::routines::cuda::SparseAddEqual(ret.Data(), ret.Size(), lhs.ValuesData(), lhs.IndicesData(), lhs.NonZeroes(), ScalarType(1)));
		}
		return ret;
	}

	template<VectorExpression DenseVecT, SparseVectorExpression SparseVecT>
	Vector<typename std::remove_cvref_t<SparseVecT>::ScalarType, std::remove_cvref_t<SparseVecT>::DomainValue> operator-(const DenseVecT& lhs, const SparseVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<SparseVecT>::ScalarType;
		return rhs.Add(lhs, ScalarType(-1));
	}

	template<SparseVectorExpression LhsVecT, SparseVectorExpression RhsVecT>
	SparseVector<typename std::remove_cvref_t<LhsVecT>::ScalarType, std::remove_cvref_t<LhsVecT>::DomainValue> operator+(const LhsVecT& lhs, const RhsVecT& rhs) noexcept
	{
		using ScalarType = typename std::remove_cvref_t<LhsVecT>::ScalarType;
		return lhs.Add(rhs, ScalarType(1));
	}
}	 // namespace la
