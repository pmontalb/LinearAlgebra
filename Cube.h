
#pragma once

#include "Impl/Buffer.h"
#include "Matrix.h"
#include "Vector.h"

#include "Buffers/MemoryCube.h"

#include <memory>

namespace la
{
	template<typename T, Provider ProviderT>
	class Cube: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		// constructors
		Cube() = default;
		Cube(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices, const T value) noexcept;
		Cube(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices) noexcept;
		Cube(const Cube& rhs) noexcept;
		Cube(Cube&& rhs) noexcept;
		Cube& operator=(const Cube& rhs) noexcept;
		Cube& operator=(Cube&& rhs) noexcept;
		explicit Cube(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices) noexcept;

		~Cube() noexcept;

		[[nodiscard]] std::vector<T> Get() const noexcept;
		[[nodiscard]] std::vector<T> Get(const std::size_t matrix) const noexcept;
		[[nodiscard]] std::vector<T> Get(const std::size_t column, const std::size_t matrix) const noexcept;
		[[nodiscard]] const Matrix<T, ProviderT>& GetMatrix(const std::size_t matrix) const noexcept;
		[[nodiscard]] Matrix<T, ProviderT>& GetMatrix(const std::size_t matrix) noexcept;
		[[nodiscard]] Vector<T, ProviderT> AsVector() noexcept;

		// flat access
		[[nodiscard]] T operator[](const std::size_t i) const noexcept;
		[[nodiscard]] T& operator[](const std::size_t i) noexcept;
		// row-col-mat access
		[[nodiscard]] T operator()(const std::size_t i, const std::size_t j, const std::size_t k) const noexcept;
		[[nodiscard]] T& operator()(const std::size_t i, const std::size_t j, const std::size_t k) noexcept;


		// initializers
		template<typename U>
		constexpr Cube& CopyFrom(U&& rhs) noexcept;
		constexpr Cube& Fill(const T value) noexcept;
		constexpr Cube& LinSpace(const T x0, const T x1) noexcept;

		// utilities
		void SetMatrix(const Matrix<T, ProviderT>& columnWiseMatrix, const std::size_t matrix) noexcept;
		void SetColumn(const Vector<T, ProviderT>& columnVector, const std::size_t column, const std::size_t matrix) noexcept;
		[[nodiscard]] constexpr auto Rows() const noexcept { return _buffer.nRows; }
		[[nodiscard]] constexpr auto Cols() const noexcept { return _buffer.nCols; }
		[[nodiscard]] constexpr auto Matrices() const noexcept { return _buffer.nCubes; }
		[[nodiscard]] constexpr auto Size() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr auto Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		// BLAS
		static void KroneckerProduct(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;
		static void AccumulateKroneckerProduct(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha = T(1));

		[[nodiscard]] Matrix<T, ProviderT> CubeWiseSum() const noexcept;
		void CubeWiseSum(Matrix<T, ProviderT>& out) const noexcept;

		[[nodiscard]] Cube BatchedMultiply(const Cube& rhs) const noexcept;
		void BatchedMultiply(Cube& out, const Cube& rhs) const noexcept;

		[[nodiscard]] Cube BatchedMultiply(const Matrix<T, ProviderT>& rhs) const noexcept;
		void BatchedMultiply(Cube& out, const Matrix<T, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> BatchedDot(const Matrix<T, ProviderT>& rhs) const noexcept;
		void BatchedDot(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> BatchedDot(const Vector<T, ProviderT>& rhs) const noexcept;
		void BatchedDot(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& rhs) const noexcept;

		Cube operator*(const Cube& rhs) const noexcept;
		Matrix<T, ProviderT> operator*(const Matrix<T, ProviderT>& rhs) const noexcept;

		// random
		Cube& RandomUniform(const unsigned seed = 1234) noexcept;
		Cube& RandomGaussian(const unsigned seed = 1234) noexcept;

		// Extra
		[[nodiscard]] int AbsoluteMinimumIndex() const noexcept;
		[[nodiscard]] int AbsoluteMaximumIndex() const noexcept;
		[[nodiscard]] T AbsoluteMinimum() const noexcept;
		[[nodiscard]] T AbsoluteMaximum() const noexcept;
		[[nodiscard]] T Minimum() const noexcept;
		[[nodiscard]] T Maximum() const noexcept;
		[[nodiscard]] T Sum() const noexcept;

		// Serialization
		void ToBinaryFile(const std::filesystem::path& file, const bool compressed = true, const std::string& mode = "w") const noexcept;
		void FromBinaryFile(const std::filesystem::path& file, const bool compressed = true, const bool useMemoryMapping = true) noexcept;

	private:
		void SetUp(const std::size_t nMatrices) noexcept;

	private:
		buffer::MemoryCube<ProviderT, Domain> _buffer {};
		std::vector<Matrix<T, ProviderT>> _matrices {};
	};

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	[[nodiscard]] OStream& operator<<(OStream& os, const Cube<T, ProviderT>& c);
	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Cube<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Cube<T, ProviderT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Cube<T, ProviderT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices, const unsigned seed = 1234) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] Cube<T, ProviderT> KroneckerProduct(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;
	template<typename T, Provider ProviderT>
	void KroneckerProduct(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha = T(1)) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Matrix<T, ProviderT>& lhs, const Cube<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	void BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Cube<T, ProviderT>& rhs) noexcept;

	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Cube<T, ProviderT> ZerosLike(const Cube<T, ProviderT>& rhs) noexcept;
	template<typename T, Provider ProviderT>
	[[nodiscard]] constexpr Cube<T, ProviderT> EmptyLike(const Cube<T, ProviderT>& rhs) noexcept;

}	 // namespace la


#include "Impl/Cube.tpp"
