
#pragma once

#include "Impl/Buffer.h"
#include "Vector.h"

#include "Buffers/SparseMemoryBuffer.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class Matrix;
	template<typename T, Provider ProviderT>
	class IDenseSolver;

	template<typename T, Provider ProviderT>
	class SparseVector: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		struct SparseKeyValuePair
		{
			std::size_t denseIndex;
			T value;
			SparseKeyValuePair(const std::size_t denseIndex_, const T value_) noexcept : denseIndex(denseIndex_), value(value_) {}
		};

		// constructors
		SparseVector() = default;

		// NB: assumes the vector is sorted and contains no duplicates
		explicit SparseVector(std::vector<SparseKeyValuePair>& keyValuePairs, const std::size_t denseSize) noexcept;
		SparseVector(const SparseVector& rhs) noexcept;
		SparseVector(SparseVector&& rhs) noexcept;
		SparseVector& operator=(const SparseVector& rhs) noexcept;
		SparseVector& operator=(SparseVector&& rhs) noexcept;
		~SparseVector() noexcept;

		// returns the dense equivalent
		[[nodiscard]] std::vector<T> Get() const noexcept;

		Vector<T, ProviderT> AsDense() const noexcept;

		// BLAS
		[[nodiscard]] Vector<T, ProviderT> Add(const Vector<T, ProviderT>& rhs, const T alpha = T(1)) const noexcept;
		// WARNING: the functions below require the same sparsity pattern
		[[nodiscard]] SparseVector Add(const SparseVector& rhs, const T alpha = T(1)) noexcept;
		SparseVector& AddEqual(const SparseVector& rhs, const T alpha = T(1)) noexcept;
		SparseVector& Scale(const T alpha) noexcept;

		// Utilities
		[[nodiscard]] constexpr auto Size() const noexcept { return _denseSize; }
		[[nodiscard]] constexpr auto Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr auto NonZeroes() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		template<typename OStream>
		[[nodiscard]] friend OStream& operator<<(OStream& os, const SparseVector& v)
		{
			const auto vec = v.Get();
			for (const auto& x : vec)
				os << x << ",";

			return os;
		}

	private:
		std::size_t _denseSize = 0;
		la::buffer::SparseMemoryBuffer<ProviderT, Domain> _buffer { 0x0, 0, 0x0 };
	};

	// static API
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator+(const SparseVector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator+(const Vector<T, ProviderT>& lhs, const SparseVector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator-(const SparseVector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator-(const Vector<T, ProviderT>& lhs, const SparseVector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT> operator+(const SparseVector<T, ProviderT>& lhs, const SparseVector<T, ProviderT>& rhs) noexcept;
}	 // namespace la

#include "Impl/SparseVector.tpp"
