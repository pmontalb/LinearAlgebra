
#include <iomanip>
#include <ostream>

namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const std::size_t nRows, const std::size_t nCols) noexcept : Base(true), _buffer(0x0, nRows, nCols)
	{
		assert(nRows > 0);
		assert(nCols > 0);
		this->Alloc(_buffer);
		SetUp(nCols);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const std::size_t nRows, const std::size_t nCols, const T value) noexcept : Matrix(nRows, nCols)
	{
		Fill(value);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const std::size_t nRows) noexcept : Matrix(nRows, nRows)
	{
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const Matrix& rhs) noexcept : Matrix(rhs._buffer.nRows, rhs._buffer.nCols)
	{
		Base::CopyFrom(_buffer, rhs._buffer);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(Matrix&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer)
	{
		rhs._buffer = {};
		SetUp(Cols());
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const la::buffer::MemoryTile<ProviderT, Domain>& nonOwningBuffer) noexcept : Base(false), _buffer(nonOwningBuffer)
	{
		SetUp(Cols());
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::operator=(Matrix&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			this->Free(_buffer);

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		rhs._buffer = {};

		SetUp(Cols());
		return *this;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::operator=(const Matrix& rhs) noexcept
	{
		// deallocate only if it's been previously allocated with different size
		bool needAlloc = _buffer.pointer == 0x0;
		if (!needAlloc && _buffer.size != rhs.Size())
		{
			needAlloc = true;
			this->Free(_buffer);
		}

		_buffer.size = rhs.Size();
		_buffer.nRows = rhs.Rows();
		_buffer.nCols = rhs.Cols();

		if (needAlloc)
			this->Alloc(_buffer);
		Base::CopyFrom(_buffer, rhs._buffer);

		SetUp(Cols());

		return *this;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const Matrix& rhs, const std::size_t colStart, const std::size_t colEnd) noexcept : Base(false), _buffer(rhs._buffer)
	{
		assert(colStart < colEnd);
		assert(colEnd <= Cols());

		const auto nCols = colEnd - colStart;
		_buffer.nCols = nCols;
		_buffer.size = _buffer.nRows * nCols;

		const auto colStartShift = colStart * Rows() * _buffer.ElementarySize();
		_buffer.pointer += colStartShift;

		SetUp(nCols);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const Vector<T, ProviderT>& rhs, const std::size_t startOffset, const std::size_t nRows, const std::size_t nCols) noexcept : Base(false), _buffer(0x0, nRows, nCols)
	{
		assert(startOffset + nRows * nCols <= rhs.Size());
		_buffer.pointer = rhs.GetBuffer().pointer + startOffset * rhs.GetBuffer().ElementarySize();
		SetUp(nCols);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const Vector<T, ProviderT>& rhs) noexcept : Matrix(rhs, 0, rhs.Size(), 1)
	{
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::Matrix(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols) noexcept : Matrix(nRows, nCols)
	{
		CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::SetUp(const std::size_t nCols) noexcept
	{
		_columns.clear();
		_columns.reserve(nCols);
		for (std::size_t i = 0; i < nCols; i++)
			_columns.emplace_back(la::buffer::MemoryBuffer<ProviderT, Domain> { _buffer.pointer + i * Rows() * _buffer.ElementarySize(), _buffer.nRows });

		assert(_columns.size() == nCols);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>::~Matrix() noexcept
	{
		this->Free(_buffer);
	}

	template<typename T, Provider ProviderT>
	std::vector<T> Matrix<T, ProviderT>::Get() const noexcept
	{
		return Base::Get(_buffer);
	}
	template<typename T, Provider ProviderT>
	std::vector<T> Matrix<T, ProviderT>::Get(const std::size_t column) const noexcept
	{
		return _columns[column].Get();
	}
	template<typename T, Provider ProviderT>
	const Vector<T, ProviderT>& Matrix<T, ProviderT>::Column(const std::size_t column) const noexcept
	{
		return _columns[column];
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT>& Matrix<T, ProviderT>::Column(const std::size_t column) noexcept
	{
		return _columns[column];
	}
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> Matrix<T, ProviderT>::AsVector() noexcept
	{
		return Vector<T, ProviderT>(_buffer);
	}

	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::operator[](const std::size_t i) const noexcept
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
	T& Matrix<T, ProviderT>::operator[](const std::size_t i) noexcept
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
	T Matrix<T, ProviderT>::operator()(const std::size_t i, const std::size_t j) const noexcept
	{
		if constexpr (!OnHost<ProviderT>())
		{
			// you should never use this when on device,
			// you need to write a kernel or use some predefined operation
			std::abort();
		}
		assert(i < _buffer.nRows);
		assert(j < _buffer.nCols);
		return _buffer.GetPointer()[i + j * _buffer.nRows];
	}
	template<typename T, Provider ProviderT>
	T& Matrix<T, ProviderT>::operator()(const std::size_t i, const std::size_t j) noexcept
	{
		if constexpr (!OnHost<ProviderT>())
		{
			// you should never use this when on device,
			// you need to write a kernel or use some predefined operation
			std::abort();
		}
		assert(i < _buffer.nRows);
		assert(j < _buffer.nCols);
		return _buffer.GetPointer()[i + j * _buffer.nRows];
	}

	// initializers
	template<typename T, Provider ProviderT>
	template<typename U>
	constexpr Matrix<T, ProviderT>& Matrix<T, ProviderT>::CopyFrom(U&& rhs) noexcept
	{
		if constexpr (std::is_base_of_v<detail::Buffer<ProviderT, Domain>, std::decay_t<U>>)
			Base::CopyFrom(_buffer, rhs.GetBuffer());
		else
			Base::CopyFrom(_buffer, rhs);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT>& Matrix<T, ProviderT>::Fill(const T value) noexcept
	{
		Base::Fill(_buffer, value);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT>& Matrix<T, ProviderT>::Reciprocal() noexcept
	{
		Base::Reciprocal(_buffer);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT>& Matrix<T, ProviderT>::LinSpace(const T x0, const T x1) noexcept
	{
		Base::LinSpace(_buffer, x0, x1);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT>& Matrix<T, ProviderT>::MakeIdentity() noexcept
	{
		Base::Eye(_buffer);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT>& Matrix<T, ProviderT>::Transpose() noexcept
	{
		Matrix<T, ProviderT> copy(Cols(), Rows());
		la::Transpose(copy, *this);
		CopyFrom(copy);
		std::swap(_buffer.nRows, _buffer.nCols);
		_buffer.leadingDimension = _buffer.nRows;

		return *this;
	}

	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::SetColumn(const Vector<T, ProviderT>& columnVector, const std::size_t column) noexcept
	{
		_columns[column].CopyFrom(columnVector);
	}

	// Level-1 BLAS
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::Add(const Matrix& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const T alpha, const T beta) noexcept
	{
		Matrix ret(*this);
		ret.AddEqual(rhs, lhsOperation, rhsOperation, alpha, beta);
		return ret;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::AddEqual(const Matrix& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const T alpha, const T beta) noexcept
	{
		Base::AddEqual(_buffer, rhs._buffer, lhsOperation, rhsOperation, alpha, beta);
		return *this;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::Scale(const T alpha) noexcept
	{
		Base::Scale(_buffer, alpha);
		return *this;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::ElementWiseProduct(const Matrix<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Base::ElementWiseProduct(_buffer, _buffer, rhs._buffer, alpha);
		return *this;
	}

	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::EuclideanNorm() const noexcept
	{
		return Base::EuclideanNorm(_buffer);
	}

	// Level-2 BLAS
	// y = alpha * A * x + beta * y
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Matrix<T, ProviderT>::Dot(const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		Vector<T, ProviderT> ret(Rows());
		Dot(ret, rhs, lhsOperation, alpha, beta);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::Dot(Vector<T, ProviderT>& out, const Vector<T, ProviderT>& rhs, const MatrixOperation lhsOperation, const T alpha, const T beta) const noexcept
	{
		if (lhsOperation == MatrixOperation::None)
		{
			assert(Cols() == rhs.Size());
			assert(Rows() == out.Size());
		}
		else
		{
			assert(Rows() == rhs.Size());
			assert(Cols() == out.Size());
		}

		Base::Dot(out.GetBuffer(), _buffer, rhs.GetBuffer(), lhsOperation, alpha, beta);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::AddEqualBroadcast(const Vector<T, ProviderT>& rhs, const bool rowWise, const T alpha) noexcept
	{
		const size_t onesSize = !rowWise ? Cols() : Rows();
		Vector<T, ProviderT> ones(onesSize, T(1));
		AddEqualBroadcast(rhs, ones, rowWise, alpha);

		return *this;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::AddEqualBroadcast(const Vector<T, ProviderT>& rhs, const Vector<T, ProviderT>& ones, const bool rowWise, const T alpha) noexcept
	{
		assert((rowWise && rhs.Size() == Cols()) || (!rowWise && rhs.Size() == Rows()));
		assert((rowWise && ones.Size() == Rows()) || (!rowWise && ones.Size() == Cols()));

		if (rowWise)
			Base::KroneckerProduct(_buffer, ones.GetBuffer(), rhs.GetBuffer(), alpha);
		else
			Base::KroneckerProduct(_buffer, rhs.GetBuffer(), ones.GetBuffer(), alpha);

		return *this;
	}

	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::KroneckerProduct(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Base::KroneckerProduct(out.GetBuffer(), lhs.GetBuffer(), rhs.GetBuffer(), alpha);
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Matrix<T, ProviderT>::RowWiseSum() const noexcept
	{
		Vector<T, ProviderT> ret(Rows());
		RowWiseSum(ret);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::RowWiseSum(Vector<T, ProviderT>& out) const noexcept
	{
		Vector<T, ProviderT> ones(Cols(), 1.0);
		RowWiseSum(out, ones);
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::RowWiseSum(Vector<T, ProviderT>& out, Vector<T, ProviderT>& cache) const noexcept
	{
		Base::RowWiseSum(out.GetBuffer(), _buffer, cache.GetBuffer(), MatrixOperation::None);
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Matrix<T, ProviderT>::ColumnWiseSum() const noexcept
	{
		Vector<T, ProviderT> ret(Cols());
		ColumnWiseSum(ret);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::ColumnWiseSum(Vector<T, ProviderT>& out) const noexcept
	{
		Vector<T, ProviderT> ones(Rows(), 1.0);
		ColumnWiseSum(out, ones);
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::ColumnWiseSum(Vector<T, ProviderT>& out, Vector<T, ProviderT>& cache) const noexcept
	{
		Base::RowWiseSum(out.GetBuffer(), _buffer, cache.GetBuffer(), MatrixOperation::Transpose);
	}

	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::ScaleColumns(const Vector<T, ProviderT>& alpha) noexcept
	{
		assert(Cols() == alpha.Size());

		Base::ScaleColumns(_buffer, alpha.GetBuffer());
	}

	// Level-3 BLAS
	// A = alpha * B * C + beta * A
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::Multiply(const Matrix& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const T alpha, const T beta) const noexcept
	{
		std::size_t nRows;
		if (lhsOperation == MatrixOperation::None)
			nRows = Rows();
		else
			nRows = Cols();

		std::size_t nCols;
		if (rhsOperation == MatrixOperation::None)
			nCols = rhs.Cols();
		else
			nCols = rhs.Rows();

		Matrix<T, ProviderT> ret(nRows, nCols);
		Multiply(ret, rhs, lhsOperation, rhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::Multiply(Matrix& out, const Matrix& rhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const T alpha, const T beta) const noexcept
	{
		std::size_t nRowsEnd;
		std::size_t nColsEnd;
		if (lhsOperation == MatrixOperation::None)
		{
			nRowsEnd = Rows();
			nColsEnd = Cols();
		}
		else
		{
			nRowsEnd = Cols();
			nColsEnd = Rows();
		}

		std::size_t nColsRhsEnd;
		if (rhsOperation == MatrixOperation::None)
			nColsRhsEnd = rhs.Cols();
		else
			nColsRhsEnd = rhs.Rows();

		SubMultiply(out, rhs, 0, 0, nRowsEnd, nColsEnd, 0, nColsRhsEnd, lhsOperation, rhsOperation, alpha, beta);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::SubMultiply(const Matrix& rhs, const size_t rowStart, const size_t colStart, const size_t nRows, const size_t nCols, const size_t colRhsStart,
														   const size_t nColsRhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const T alpha, const T beta) const noexcept
	{
		Matrix<T, ProviderT> ret(Rows(), Cols(), 0.0);
		SubMultiply(ret, rhs, rowStart, colStart, nRows, nCols, colRhsStart, nColsRhs, lhsOperation, rhsOperation, alpha, beta);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::SubMultiply(Matrix& out, const Matrix& rhs, const size_t rowStart, const size_t colStart, const size_t nRows, const size_t nCols, const size_t colRhsStart,
										   const size_t nColsRhs, const MatrixOperation lhsOperation, const MatrixOperation rhsOperation, const T alpha, const T beta) const noexcept
	{
		auto shiftedLhsBuffer = _buffer;
		auto shiftedRhsBuffer = rhs.GetBuffer();
		auto shiftedOutBuffer = out.GetBuffer();
		if (rhsOperation == MatrixOperation::Transpose)
		{
			shiftedRhsBuffer.nRows = rhs.Cols();
			shiftedRhsBuffer.nCols = rhs.Rows();
		}

		if (lhsOperation == MatrixOperation::None)
			assert(Cols() == shiftedRhsBuffer.nRows);
		else
		{
			shiftedLhsBuffer.nRows = Cols();
			shiftedLhsBuffer.nCols = Rows();
			assert(Rows() == shiftedRhsBuffer.nRows);
		}

		assert(rowStart <= (lhsOperation == MatrixOperation::None ? Rows() : Cols()));
		assert(nRows + rowStart <= (lhsOperation == MatrixOperation::None ? Rows() : Cols()));
		assert(colStart <= (lhsOperation == MatrixOperation::None ? Cols() : Rows()));
		assert(nCols + colStart <= (lhsOperation == MatrixOperation::None ? Cols() : Rows()));
		assert(colRhsStart <= (rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows()));
		assert(colRhsStart + nColsRhs <= (rhsOperation == MatrixOperation::None ? rhs.Cols() : rhs.Rows()));

		std::size_t rowOffset;
		std::size_t colOffset;
		std::size_t rowRhsOffset;
		std::size_t colRhsOffset;
		if (lhsOperation == MatrixOperation::None)
		{
			rowOffset = rowStart * _buffer.ElementarySize();
			colOffset = colStart * Rows() * _buffer.ElementarySize();
			rowRhsOffset = 0 * rhs._buffer.ElementarySize();
			colRhsOffset = colRhsStart * rhs.Rows() * rhs._buffer.ElementarySize();
		}
		else
		{
			rowOffset = rowStart * Cols() * _buffer.ElementarySize();
			colOffset = colStart * _buffer.ElementarySize();
			rowRhsOffset = 0 * rhs.Cols() * rhs._buffer.ElementarySize();
			colRhsOffset = colRhsStart * rhs._buffer.ElementarySize();
		}

		shiftedOutBuffer.pointer += rowOffset + colRhsOffset;
		shiftedLhsBuffer.pointer += rowOffset + colOffset;
		shiftedRhsBuffer.pointer += rowRhsOffset + colRhsOffset;

		Base::SubMultiply(shiftedOutBuffer, shiftedLhsBuffer, shiftedRhsBuffer, nRows, nCols, nColsRhs, lhsOperation, rhsOperation, alpha, beta);
	}

	// random
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::RandomUniform(const unsigned seed) noexcept
	{
		Base::RandomUniform(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::RandomGaussian(const unsigned seed) noexcept
	{
		Base::RandomGaussian(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::RandomShuffle(const unsigned seed) noexcept
	{
		Base::RandomShuffle(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::RandomShufflePair(Matrix& other, const unsigned seed) noexcept
	{
		Base::RandomShufflePair(_buffer, other._buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::RandomShuffleColumns(const unsigned seed) noexcept
	{
		Base::RandomShuffleColumns(_buffer, seed);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::RandomShuffleColumnsPair(Matrix& other, const unsigned seed) noexcept
	{
		Base::RandomShuffleColumnsPair(_buffer, other._buffer, seed);
		return *this;
	}

	// Extra
	template<typename T, Provider ProviderT>
	int Matrix<T, ProviderT>::AbsoluteMinimumIndex() const noexcept
	{
		return Base::AbsoluteMinimumIndex(_buffer);
	}
	template<typename T, Provider ProviderT>
	int Matrix<T, ProviderT>::AbsoluteMaximumIndex() const noexcept
	{
		return Base::AbsoluteMaximumIndex(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::AbsoluteMinimum() const noexcept
	{
		return Base::AbsoluteMinimum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::AbsoluteMaximum() const noexcept
	{
		return Base::AbsoluteMaximum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::Minimum() const noexcept
	{
		return Base::Minimum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::Maximum() const noexcept
	{
		return Base::Maximum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Matrix<T, ProviderT>::Sum() const noexcept
	{
		return Base::Sum(_buffer);
	}
	template<typename T, Provider ProviderT>
	Vector<int, ProviderT> Matrix<T, ProviderT>::ColumnWiseArgAbsMinimum() const noexcept
	{
		Vector<int, ProviderT> ret(Cols());
		ColumnWiseArgAbsMinimum(ret);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::ColumnWiseArgAbsMinimum(Vector<int, ProviderT>& out) const noexcept
	{
		Base::ColumnWiseArgAbsMinimum(out.GetBuffer(), _buffer);
	}

	template<typename T, Provider ProviderT>
	Vector<int, ProviderT> Matrix<T, ProviderT>::ColumnWiseArgAbsMaximum() const noexcept
	{
		Vector<int, ProviderT> ret(Cols());
		ColumnWiseArgAbsMaximum(ret);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::ColumnWiseArgAbsMaximum(Vector<int, ProviderT>& out) const noexcept
	{
		Base::ColumnWiseArgAbsMaximum(out.GetBuffer(), _buffer);
	}

	// operators
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::operator+(const Matrix& rhs) const noexcept
	{
		Matrix ret(*this);
		ret += rhs;

		return ret;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::operator+=(const Matrix& rhs) noexcept
	{
		AddEqual(rhs);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::operator-(const Matrix& rhs) const noexcept
	{
		Matrix ret(*this);
		ret -= rhs;

		return ret;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::operator-=(const Matrix& rhs) noexcept
	{
		AddEqual(rhs, MatrixOperation::None, MatrixOperation::None, T(1), T(-1));
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::operator%(const Matrix& rhs) const noexcept
	{
		Matrix ret(*this);
		ret.ElementWiseProduct(rhs);

		return ret;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::operator%=(const Matrix& rhs) noexcept
	{
		ElementWiseProduct(rhs);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Matrix<T, ProviderT>::operator*(const T& rhs) const noexcept
	{
		Matrix ret(*this);
		ret.Scale(rhs);

		return ret;
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Matrix<T, ProviderT>::operator*=(const T& rhs) noexcept
	{
		Scale(rhs);
		return *this;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> Matrix<T, ProviderT>::operator*(const Vector<T, ProviderT>& rhs) const noexcept
	{
		assert(Cols() == rhs.Size());

		Vector<T, ProviderT> ret(Rows());
		Dot(ret, rhs);

		return ret;
	}

	// serialization
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::ToBinaryFile(const std::filesystem::path& file, const bool compressed, const std::string& mode) const noexcept
	{
		const auto m = Get();
		if (!compressed)
			npypp::Save(file.c_str(), m, { Rows(), Cols() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), m, { Rows(), Cols() }, mode);
	}
	template<typename T, Provider ProviderT>
	void Matrix<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file, const bool compressed, const bool useMemoryMapping) noexcept
	{
		npypp::MultiDimensionalArray<T> m;
		if (!compressed)
			m = npypp::LoadFull<T>(file.c_str(), useMemoryMapping);
		else
			m = npypp::LoadCompressedFull<T>(file.c_str()).begin()->second;

		assert(m.shape.size() == 2);
		*this = Matrix<T, ProviderT>(m.data, m.shape[0], m.shape[1]);
	}
	// static API
	template<typename OStream, typename T, Provider ProviderT>
	OStream& operator<<(OStream& os, const Matrix<T, ProviderT>& m)
	{
		const auto mat = m.Get();

		for (std::size_t i = 0; i < m.Rows(); ++i)
		{
			for (std::size_t j = 0; j < m.Cols(); ++j)
				os << mat[i + j * m.Rows()] << ",";
			os << "\n";
		}

		return os;
	}


	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT> Eye(const std::size_t nRows) noexcept
	{
		Matrix<T, ProviderT> ret(nRows, nRows);
		ret.MakeIdentity();
		return ret;
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols) noexcept
	{
		Matrix<T, ProviderT> ret(nRows, nCols);
		ret.LinSpace(x0, x1);
		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const unsigned seed) noexcept
	{
		Matrix<T, ProviderT> ret(nRows, nCols);
		ret.RandomUniform(seed);
		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const unsigned seed) noexcept
	{
		Matrix<T, ProviderT> ret(nRows, nCols);
		ret.RandomGaussian(seed);
		return ret;
	}
	template<typename T, Provider ProviderT>
	void RandomShufflePair(Matrix<T, ProviderT>& m1, Matrix<T, ProviderT>& m2, const unsigned seed) noexcept
	{
		m1.RandomShufflePair(m2, seed);
	}
	template<typename T, Provider ProviderT>
	void RandomShuffleColumnsPair(Matrix<T, ProviderT>& m1, Matrix<T, ProviderT>& m2, const unsigned seed) noexcept
	{
		m1.RandomShuffleColumnsPair(m2, seed);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator+(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept
	{
		Matrix<T, ProviderT> ret(lhs);
		ret += rhs;
		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator-(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept
	{
		Matrix<T, ProviderT> ret(lhs);
		ret -= rhs;
		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator%(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept
	{
		Matrix<T, ProviderT> ret(lhs);
		ret %= rhs;
		return ret;
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> operator*(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs) noexcept
	{
		return lhs.Multiply(rhs);
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator*(const Matrix<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		return lhs.Dot(rhs);
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> KroneckerProduct(const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Matrix<T, ProviderT> ret(lhs.Size(), rhs.Size(), 0.0);
		KroneckerProduct(ret, lhs, rhs, alpha);

		return ret;
	}

	template<typename T, Provider ProviderT>
	void KroneckerProduct(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Matrix<T, ProviderT>::KroneckerProduct(out, lhs, rhs, alpha);
	}

	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT> ZerosLike(const Matrix<T, ProviderT>& rhs) noexcept
	{
		return Matrix<T, ProviderT>(rhs.Rows(), rhs.Cols(), T(0));
	}
	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT> EmptyLike(const Matrix<T, ProviderT>& rhs) noexcept
	{
		return Matrix<T, ProviderT>(rhs.Rows(), rhs.Cols());
	}

	template<typename T, Provider ProviderT>
	constexpr void Transpose(Matrix<T, ProviderT>& AT, const Matrix<T, ProviderT>& A) noexcept
	{
		assert(AT.Rows() == A.Cols());
		assert(AT.Cols() == A.Rows());
		detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>::Transpose(AT.GetBuffer(), A.GetBuffer());
	}
	template<typename T, Provider ProviderT>
	constexpr Matrix<T, ProviderT> Transpose(const Matrix<T, ProviderT>& A) noexcept
	{
		Matrix<T, ProviderT> ret(A.Cols(), A.Rows());
		Transpose(ret, A);

		return ret;
	}
}	 // namespace la
