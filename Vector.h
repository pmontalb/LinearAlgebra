
#pragma once

#include "Impl/Buffer.h"

#include "Buffers/MemoryBuffer.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class Matrix;
	template<typename T, Provider ProviderT>
	class IDenseSolver;

	template<typename T, Provider ProviderT>
	class SparseVector;

	template<typename T, Provider ProviderT>
	class SparseMatrix;

	template<typename T, Provider ProviderT>
	class Vector: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

		template<typename U, Provider P>
		friend class Matrix;

		template<typename U, Provider P>
		friend class IDenseSolver;

		template<typename U, Provider P>
		friend class SparseVector;

		template<typename U, Provider P>
		friend class SparseMatrix;

	public:
		// constructors
		Vector() = default;
		explicit Vector(const std::size_t size) noexcept;
		explicit Vector(const std::size_t size, const T value) noexcept;
		Vector(const Vector& rhs) noexcept;
		Vector(Vector&& rhs) noexcept;
		Vector& operator=(const Vector& rhs) noexcept;
		Vector& operator=(Vector&& rhs) noexcept;
		Vector(const std::vector<T>& rhs) noexcept;
		Vector(const la::buffer::MemoryBuffer<ProviderT, Domain>& nonOwningBuffer) noexcept;
		~Vector() noexcept;

		[[nodiscard]] std::vector<T> Get() const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> AsMatrix() const noexcept;

		[[nodiscard]] T operator[](const std::size_t i) const noexcept
		{
			if constexpr (!OnHost<ProviderT>())
			{
				// you should never use this when on device,
				// you need to write a kernel or use some predefined operation
				std::abort();
			}
			assert(i < _buffer.size);
			return _buffer.GetPointer()[i];
		}
		[[nodiscard]] T& operator[](const std::size_t i) noexcept
		{
			if constexpr (!OnHost<ProviderT>())
			{
				// you should never use this when on device,
				// you need to write a kernel or use some predefined operation
				std::abort();
			}
			assert(i < _buffer.size);
			return _buffer.GetPointer()[i];
		}

		// initializers
		template<typename U>
		constexpr Vector& CopyFrom(U&& rhs) noexcept;
		constexpr Vector& Fill(const T value) noexcept;
		constexpr Vector& Reciprocal() noexcept;
		constexpr Vector& LinSpace(const T x0, const T x1) noexcept;

		// random
		Vector& RandomUniform(const unsigned seed = 1234) noexcept;
		Vector& RandomGaussian(const unsigned seed = 1234) noexcept;
		Vector& RandomShuffle(const unsigned seed = 1234) noexcept;
		Vector& RandomShufflePair(Vector& other, const unsigned seed = 1234) noexcept;

		// BLAS
		[[nodiscard]] Vector Add(const Vector& rhs, const T alpha = T(1)) noexcept;
		Vector& AddEqual(const Vector& rhs, const T alpha = T(1)) noexcept;
		Vector& Scale(const T alpha) noexcept;
		Vector& ElementWiseProduct(const Vector& rhs, const T alpha = T(1)) noexcept;
		[[nodiscard]] T EuclideanNorm() const noexcept;

		// Extra
		[[nodiscard]] int AbsoluteMinimumIndex() const noexcept;
		[[nodiscard]] int AbsoluteMaximumIndex() const noexcept;
		[[nodiscard]] T AbsoluteMinimum() const noexcept;
		[[nodiscard]] T AbsoluteMaximum() const noexcept;
		[[nodiscard]] T Minimum() const noexcept;
		[[nodiscard]] T Maximum() const noexcept;
		[[nodiscard]] T Sum() const noexcept;

		// Utilities
		[[nodiscard]] constexpr auto Size() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr auto Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		template<typename OStream>
		[[nodiscard]] friend OStream& operator<<(OStream& os, const Vector& v)
		{
			const auto vec = v.Get();
			for (const auto& x : vec)
				os << x << ",";

			return os;
		}

		// operators
		[[nodiscard]] Vector operator+(const Vector& rhs) const noexcept;
		Vector& operator+=(const Vector& rhs) noexcept;
		[[nodiscard]] Vector operator-(const Vector& rhs) const noexcept;
		Vector& operator-=(const Vector& rhs) noexcept;
		[[nodiscard]] Vector operator%(const Vector& rhs) const noexcept;
		Vector& operator%=(const Vector& rhs) noexcept;
		[[nodiscard]] Vector operator*(const T& rhs) const noexcept;
		Vector& operator*=(const T& rhs) noexcept;

	private:
		la::buffer::MemoryBuffer<ProviderT, Domain> _buffer = { 0x0, 0 };
	};

	// static API
	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Vector<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t size) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> RandomUniform(const std::size_t size, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> RandomGaussian(const std::size_t size, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	void RandomShufflePair(Vector<T, ProviderT>& v1, Vector<T, ProviderT>& v2, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> operator+(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> operator-(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> operator%(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Vector<T, ProviderT> ZerosLike(Vector<T, ProviderT>& rhs) noexcept;
}	 // namespace la

#include "Impl/Vector.tpp"
