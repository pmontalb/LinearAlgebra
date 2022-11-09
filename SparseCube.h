
#pragma once

#include "Impl/Buffer.h"
#include "Vector.h"
#include "Matrix.h"
#include "Cube.h"
#include "SparseMatrix.h"

#include "Buffers/SparseMemoryCube.h"

#include <memory>

namespace la
{
	template<typename T, Provider ProviderT>
	class SparseCube: public detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>
	{
		using Base = detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>;
		static constexpr auto Domain = DomainTypeTraits<T>::Domain;

	public:
		using SparseKeyValueTriple = typename SparseMatrix<T, ProviderT>::SparseKeyValueTriple;

		// constructors
		SparseCube() = default;
		SparseCube(std::vector<std::vector<SparseKeyValueTriple>>& keyValueTriples, const std::size_t nRows, const std::size_t nCols) noexcept;
		SparseCube(const SparseCube& rhs) noexcept;
		SparseCube(SparseCube&& rhs) noexcept;
		SparseCube& operator=(const SparseCube& rhs) noexcept;
		SparseCube& operator=(SparseCube&& rhs) noexcept;

		~SparseCube() noexcept;

		[[nodiscard]] const SparseMatrix<T, ProviderT>& GetMatrix(const std::size_t matrix) const noexcept;

		// utilities
		[[nodiscard]] constexpr auto Rows() const noexcept { return _buffer.nRows; }
		[[nodiscard]] constexpr auto Cols() const noexcept { return _buffer.nCols; }
		[[nodiscard]] constexpr auto Matrices() const noexcept { return _buffer.nCubes; }
		[[nodiscard]] constexpr auto Size() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr auto Empty() const noexcept { return Size() == 0; }
		[[nodiscard]] constexpr auto NonZeroes() const noexcept { return _buffer.size; }
		[[nodiscard]] constexpr const auto& GetBuffer() const noexcept { return _buffer; }
		[[nodiscard]] constexpr auto& GetBuffer() noexcept { return _buffer; }

		// BLAS
		[[nodiscard]] Matrix<T, ProviderT> BatchedDot(const Matrix<T, ProviderT>& rhs) const noexcept;
		void BatchedDot(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Matrix<T, ProviderT> BatchedDot(const Vector<T, ProviderT>& rhs) const noexcept;
		void BatchedDot(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Cube<T, ProviderT>& rhs) const noexcept;
		void BatchedMultiply(Cube<T, ProviderT>& out, const Cube<T, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Matrix<T, ProviderT>& rhs) const noexcept;
		void BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs) const noexcept;

		[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept;
		void BatchedMultiply(Cube<T, ProviderT>& out, const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept;

		[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept;
		void BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer) const noexcept;

		[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept;
		void BatchedMultiply(Cube<T, ProviderT>& out, const Cube<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept;

		[[nodiscard]] Cube<T, ProviderT> BatchedMultiply(const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept;
		void BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs, Vector<T, ProviderT>& workBuffer, const bool preprocess) const noexcept;

		Cube<T, ProviderT> operator*(const Cube<T, ProviderT>& rhs) const noexcept;
		Matrix<T, ProviderT> operator*(const Matrix<T, ProviderT>& rhs) const noexcept;

	private:
		void SetUp(const std::size_t nMatrices) noexcept;

	private:
		buffer::SparseMemoryCube<ProviderT, Domain> _buffer {};
		std::vector<SparseMatrix<T, ProviderT>> _matrices {};
	};

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	[[nodiscard]] OStream& operator<<(OStream& os, const SparseCube<T, ProviderT>& c);

}	 // namespace la


#include "Impl/SparseCube.tpp"
