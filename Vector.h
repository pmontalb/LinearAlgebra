
#pragma once

#include "Buffer.h"

namespace la
{
	template<typename T, Provider ProviderT>
	class Vector: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		// constructors
		explicit Vector(const std::size_t size) noexcept : Base(true), _buffer { 0x0, size } { this->Alloc(_buffer); }
		explicit Vector(const std::size_t size, const T value) noexcept : Vector(size) { Fill(value); }
		~Vector() noexcept { this->Free(_buffer); }
		Vector(const Vector& rhs) noexcept : Vector(rhs._buffer.size) { Base::CopyFrom(_buffer, rhs._buffer); }
		Vector(Vector&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer) { rhs._buffer = {}; }
		[[nodiscard]] std::vector<T> Get() const noexcept { return Base::Get(_buffer); }

		// initializers
		template<typename U>
		constexpr Vector& CopyFrom(U&& rhs) noexcept
		{
			Base::CopyFrom(_buffer, rhs);
			return *this;
		}
		constexpr Vector& Fill(const T value) noexcept
		{
			Base::Fill(_buffer, value);
			return *this;
		}
		constexpr Vector& Reciprocal() noexcept
		{
			Base::Reciprocal(_buffer);
			return *this;
		}
		constexpr Vector& LinSpace(const T x0, const T x1) noexcept
		{
			Base::LinSpace(_buffer, x0, x1);
			return *this;
		}

		// random
		Vector& RandomUniform(const unsigned seed = 1234) noexcept
		{
			Base::RandomUniform(_buffer, seed);
			return *this;
		}
		Vector& RandomGaussian(const unsigned seed = 1234)
		{
			Base::RandomGaussian(_buffer, seed);
			return *this;
		}
		Vector& RandomShuffle(const unsigned seed = 1234)
		{
			Base::RandomShuffle(_buffer, seed);
			return *this;
		}
		Vector& RandomShufflePair(Vector& other, const unsigned seed = 1234)
		{
			Base::RandomShufflePair(_buffer, other._buffer, seed);
			return *this;
		}

		// BLAS
		Vector Add(const Vector& rhs, const T alpha = T(1)) noexcept
		{
			Vector ret(*this);
			ret.AddEqual(rhs, alpha);
			return ret;
		}
		Vector& AddEqual(const Vector& rhs, const T alpha = T(1)) noexcept
		{
			Base::AddEqual(_buffer, rhs._buffer, alpha);
			return *this;
		}
		Vector& Scale(const T alpha) noexcept
		{
			Base::Scale(_buffer, alpha);
			return *this;
		}
		Vector& ElementWiseProduct(const Vector& rhs, const T alpha = T(1)) noexcept
		{
			Base::ElementWiseProduct(_buffer, _buffer, rhs._buffer, alpha);
			return *this;
		}
		[[nodiscard]] T EuclideanNorm() const noexcept
		{
			return Base::EuclideanNorm(_buffer);
		}

		// Extra
		[[nodiscard]] int AbsoluteMinimumIndex() const noexcept { return Base::AbsoluteMinimumIndex(_buffer); }
		[[nodiscard]] int AbsoluteMaximumIndex() const noexcept { return Base::AbsoluteMaximumIndex(_buffer); }
		[[nodiscard]] T AbsoluteMinimum() const noexcept { return Base::AbsoluteMinimum(_buffer); }
		[[nodiscard]] T AbsoluteMaximum() const noexcept { return Base::AbsoluteMaximum(_buffer); }
		[[nodiscard]] T Minimum() const noexcept { return Base::Minimum(_buffer); }
		[[nodiscard]] T Maximum() const noexcept { return Base::Maximum(_buffer); }
		[[nodiscard]] T Sum() const noexcept { return Base::Sum(_buffer); }

		// Utilities
		constexpr auto Size() const noexcept { return _buffer.size; }

		template<typename OStream>
		[[nodiscard]] friend OStream& operator<<(OStream& os, const Vector& v)
		{
			const auto vec = v.Get();
			for (const auto& x : vec)
				os << x << ",";

			return os;
		}

		// operators
		Vector operator+(const Vector& rhs) const noexcept
		{
			Vector ret(*this);
			ret += rhs;

			return ret;
		}
		Vector& operator+=(const Vector& rhs) noexcept
		{
			AddEqual(rhs);
			return *this;
		}
		Vector operator-(const Vector& rhs) const noexcept
		{
			Vector ret(*this);
			ret -= rhs;

			return ret;
		}
		Vector& operator-=(const Vector& rhs) noexcept
		{
			AddEqual(rhs, T(-1));
			return *this;
		}
		Vector operator%(const Vector& rhs) const noexcept
		{
			Vector ret(*this);
			ret.ElementWiseProduct(rhs);

			return ret;
		}
		Vector& operator%=(const Vector& rhs) noexcept
		{
			ElementWiseProduct(rhs);
			return *this;
		}
		Vector operator*(const T& rhs) const noexcept
		{
			Vector ret(*this);
			ret.Scale(rhs);

			return ret;
		}
		Vector& operator*=(const T& rhs) noexcept
		{
			Scale(rhs);
			return *this;
		}

	private:
		la::buffer::MemoryBuffer<ProviderT, Domain> _buffer;
	};

	// static API
	template<typename T, Provider ProviderT>
	constexpr inline Vector<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t size)
	{
		Vector<T, ProviderT> ret(size);
		ret.LinSpace(x0, x1);
		return ret;
	}
	template<typename T, Provider ProviderT>
	inline Vector<T, ProviderT> RandomUniform(const std::size_t size, const unsigned seed = 1234)
	{
		Vector<T, ProviderT> ret(size);
		ret.RandomUniform(seed);
		return ret;
	}
	template<typename T, Provider ProviderT>
	inline Vector<T, ProviderT> RandomGaussian(const std::size_t size, const unsigned seed = 1234)
	{
		Vector<T, ProviderT> ret(size);
		ret.RandomGaussian(seed);
		return ret;
	}
	template<typename T, Provider ProviderT>
	inline void RandomShufflePair(Vector<T, ProviderT>& v1, Vector<T, ProviderT>& v2, const unsigned seed = 1234)
	{
		v1.RandomShufflePair(v2, seed);
	}
	template<typename T, Provider ProviderT>
	inline Vector<T, ProviderT> operator+(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs)
	{
		Vector<T, ProviderT> ret(lhs);
		ret += rhs;
		return ret;
	}
	template<typename T, Provider ProviderT>
	inline Vector<T, ProviderT> operator-(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs)
	{
		Vector<T, ProviderT> ret(lhs);
		ret -= rhs;
		return ret;
	}
	template<typename T, Provider ProviderT>
	inline Vector<T, ProviderT> operator%(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs)
	{
		Vector<T, ProviderT> ret(lhs);
		ret %= rhs;
		return ret;
	}
}	 // namespace la
