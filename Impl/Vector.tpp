
#include "Matrix.h"

#include <iomanip>
#include <ostream>

namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::Vector(const std::size_t size) noexcept : Base(true), _buffer { 0x0, size }
	{
		this->Alloc(_buffer);
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::Vector(const std::size_t size, const T value) noexcept : Vector(size)
	{
		Fill(value);
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::Vector(const Vector& rhs) noexcept : Vector(rhs._buffer.size)
	{
		Base::CopyFrom(_buffer, rhs._buffer);
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::Vector(Vector&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer)
	{
		rhs._buffer = {};
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::operator=(const Vector& rhs) noexcept
	{
		// deallocate only if it's been previously allocated with different size
		bool needAlloc = _buffer.pointer == 0x0;
		if (!needAlloc && _buffer.size != rhs.Size())
		{
			needAlloc = true;
			this->Free(_buffer);
		}

		_buffer.size = rhs.Size();

		if (needAlloc)
			this->Alloc(_buffer);
		Base::CopyFrom(_buffer, rhs._buffer);

		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::operator=(Vector&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			this->Free(_buffer);

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		rhs._buffer = {};
		return *this;
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::Vector(const la::buffer::MemoryBuffer<ProviderT, Domain>& nonOwningBuffer) noexcept : Base(false), _buffer(nonOwningBuffer)
	{
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::Vector(const std::vector<T>& rhs) noexcept : Vector(rhs.size())
	{
		CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>::~Vector() noexcept
	{
		this->Free(_buffer);
	}

	template<typename T, Provider ProviderT>
	std::vector<T> Vector<T, ProviderT>::Get() const noexcept
	{
		return Base::Get(_buffer);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Vector<T, ProviderT>::AsMatrix() const noexcept
	{
		return Matrix<T, ProviderT> { la::buffer::MemoryTile<ProviderT, Domain> { _buffer.pointer, Size(), 1 } };
	}

	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::operator[](const std::size_t i) const noexcept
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
	template<typename T, Provider ProviderT>
	T& Vector<T, ProviderT>::operator[](const std::size_t i) noexcept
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
	template<typename T, Provider ProviderT>
	template<typename U>
	constexpr Vector<T, ProviderT>& Vector<T, ProviderT>::CopyFrom(U&& rhs) noexcept
	{
		if constexpr (std::is_base_of_v<detail::Buffer<ProviderT, Domain>, std::decay_t<U>>)
			Base::CopyFrom(_buffer, rhs._buffer);
		else
			Base::CopyFrom(_buffer, rhs);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT>& Vector<T, ProviderT>::Fill(const T value) noexcept
	{
		Base::Fill(_buffer, value);
		return *this;
	}
	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT>& Vector<T, ProviderT>::Reciprocal() noexcept
	{
		Base::Reciprocal(_buffer);
		return *this;
	}
	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT>& Vector<T, ProviderT>::LinSpace(const T x0, const T x1) noexcept
	{
		Base::LinSpace(_buffer, x0, x1);
		return *this;
	}

	// random
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::RandomUniform(const unsigned seed) noexcept
	{
		Base::RandomUniform(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::RandomGaussian(const unsigned seed) noexcept
	{
		Base::RandomGaussian(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::RandomShuffle(const unsigned seed) noexcept
	{
		Base::RandomShuffle(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::RandomShufflePair(Vector& other, const unsigned seed) noexcept
	{
		Base::RandomShufflePair(_buffer, other._buffer, seed);
		return *this;
	}

	// BLAS
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Vector<T, ProviderT>::Add(const Vector& rhs, const T alpha) noexcept
	{
		Vector ret(*this);
		ret.AddEqual(rhs, alpha);
		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::AddEqual(const Vector& rhs, const T alpha) noexcept
	{
		Base::AddEqual(_buffer, rhs._buffer, alpha);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::Scale(const T alpha) noexcept
	{
		Base::Scale(_buffer, alpha);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::ElementWiseProduct(const Vector& rhs, const T alpha) noexcept
	{
		Base::ElementWiseProduct(_buffer, _buffer, rhs._buffer, alpha);
		return *this;
	}
	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::EuclideanNorm() const noexcept
	{
		return Base::EuclideanNorm(_buffer);
	}

	// Extra
	template<typename T, Provider ProviderT>
	int Vector<T, ProviderT>::AbsoluteMinimumIndex() const noexcept
	{
		return Base::AbsoluteMinimumIndex(_buffer);
	}
	template<typename T, Provider ProviderT>
	int Vector<T, ProviderT>::AbsoluteMaximumIndex() const noexcept
	{
		return Base::AbsoluteMaximumIndex(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::AbsoluteMinimum() const noexcept
	{
		return Base::AbsoluteMinimum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::AbsoluteMaximum() const noexcept
	{
		return Base::AbsoluteMaximum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::Minimum() const noexcept
	{
		return Base::Minimum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::Maximum() const noexcept
	{
		return Base::Maximum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Vector<T, ProviderT>::Sum() const noexcept
	{
		return Base::Sum(_buffer);
	}

	// operators
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Vector<T, ProviderT>::operator+(const Vector& rhs) const noexcept
	{
		Vector ret(*this);
		ret += rhs;

		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::operator+=(const Vector& rhs) noexcept
	{
		AddEqual(rhs);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Vector<T, ProviderT>::operator-(const Vector& rhs) const noexcept
	{
		Vector ret(*this);
		ret -= rhs;

		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::operator-=(const Vector& rhs) noexcept
	{
		AddEqual(rhs, T(-1));
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Vector<T, ProviderT>::operator%(const Vector& rhs) const noexcept
	{
		Vector ret(*this);
		ret.ElementWiseProduct(rhs);

		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::operator%=(const Vector& rhs) noexcept
	{
		ElementWiseProduct(rhs);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Vector<T, ProviderT>::operator*(const T& rhs) const noexcept
	{
		Vector ret(*this);
		ret.Scale(rhs);

		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Vector<T, ProviderT>::operator*=(const T& rhs) noexcept
	{
		Scale(rhs);
		return *this;
	}

	// serialization
	template<typename T, Provider ProviderT>
	void Vector<T, ProviderT>::ToBinaryFile(const std::filesystem::path& file, const bool compressed, const std::string& mode) const noexcept
	{
		const auto v = Get();
		if (!compressed)
			npypp::Save(file.c_str(), v, { v.size() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), v, { v.size() }, mode);
	}

	template<typename T, Provider ProviderT>
	void Vector<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file, const bool compressed, const bool useMemoryMapping) noexcept
	{
		npypp::MultiDimensionalArray<T> v;
		if (!compressed)
			v = npypp::LoadFull<T>(file.c_str(), useMemoryMapping);
		else
			v = npypp::LoadCompressedFull<T>(file.c_str()).begin()->second;

		assert(v.shape.size() == 1);
		*this = Vector<T, ProviderT>(v.data);
	}

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	OStream& operator<<(OStream& os, const Vector<T, ProviderT>& v)
	{
		const auto vec = v.Get();
		for (const auto& x : vec)
			os << x << ",";

		return os;
	}

	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t size) noexcept
	{
		Vector<T, ProviderT> ret(size);
		ret.LinSpace(x0, x1);
		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> RandomUniform(const std::size_t size, const unsigned seed) noexcept
	{
		Vector<T, ProviderT> ret(size);
		ret.RandomUniform(seed);
		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> RandomGaussian(const std::size_t size, const unsigned seed) noexcept
	{
		Vector<T, ProviderT> ret(size);
		ret.RandomGaussian(seed);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void RandomShufflePair(Vector<T, ProviderT>& v1, Vector<T, ProviderT>& v2, const unsigned seed) noexcept
	{
		v1.RandomShufflePair(v2, seed);
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator+(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		Vector<T, ProviderT> ret(lhs);
		ret += rhs;
		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator-(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		Vector<T, ProviderT> ret(lhs);
		ret -= rhs;
		return ret;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator%(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		Vector<T, ProviderT> ret(lhs);
		ret %= rhs;
		return ret;
	}

	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT> ZerosLike(const Vector<T, ProviderT>& rhs) noexcept
	{
		return Vector<T, ProviderT>(rhs.Size(), T(0));
	}
	template<typename T, Provider ProviderT>
	constexpr Vector<T, ProviderT> EmptyLike(const Vector<T, ProviderT>& rhs) noexcept
	{
		return Vector<T, ProviderT>(rhs.Size());
	}
}	 // namespace la
