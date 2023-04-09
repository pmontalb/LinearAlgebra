
namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>::Cube(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices) noexcept : Base(true), _buffer(0x0, nRows, nCols, nMatrices)
	{
		assert(nRows > 0);
		assert(nCols > 0);
		assert(nMatrices > 0);

		this->Alloc(_buffer);
		SetUp(nMatrices);
	}
	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>::Cube(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices, const T value) noexcept : Cube(nRows, nCols, nMatrices)
	{
		Fill(value);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>::Cube(const Cube& rhs) noexcept : Cube(rhs._buffer.nRows, rhs._buffer.nCols, rhs._buffer.nCubes)
	{
		Base::CopyFrom(_buffer, rhs._buffer);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>::Cube(Cube&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer)
	{
		rhs._buffer = {};
		SetUp(Matrices());
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>& Cube<T, ProviderT>::operator=(Cube&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			this->Free(_buffer);

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		rhs._buffer = {};

		SetUp(Matrices());
		return *this;
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>& Cube<T, ProviderT>::operator=(const Cube& rhs) noexcept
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
		_buffer.nCubes = rhs.Matrices();

		if (needAlloc)
			this->Alloc(_buffer);
		Base::CopyFrom(_buffer, rhs._buffer);

		SetUp(Matrices());

		return *this;
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>::Cube(const std::vector<T>& rhs, const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices) noexcept : Cube(nRows, nCols, nMatrices)
	{
		CopyFrom(rhs);
	}

	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::SetUp(const std::size_t nMatrices) noexcept
	{
		_matrices.clear();
		_matrices.reserve(nMatrices);

		const auto matrixSize = Rows() * Cols() * _buffer.ElementarySize();
		for (std::size_t i = 0; i < nMatrices; i++)
			_matrices.emplace_back(la::buffer::MemoryTile<ProviderT, Domain> { _buffer.pointer + i * matrixSize, _buffer.nRows, _buffer.nCols });

		assert(_matrices.size() == nMatrices);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>::~Cube() noexcept
	{
		this->Free(_buffer);
	}

	template<typename T, Provider ProviderT>
	std::vector<T> Cube<T, ProviderT>::Get() const noexcept
	{
		return Base::Get(_buffer);
	}
	template<typename T, Provider ProviderT>
	std::vector<T> Cube<T, ProviderT>::Get(const std::size_t column) const noexcept
	{
		return _matrices[column].Get();
	}
	template<typename T, Provider ProviderT>
	std::vector<T> Cube<T, ProviderT>::Get(const std::size_t column, const std::size_t matrix) const noexcept
	{
		return _matrices[matrix].Column(column).Get();
	}
	template<typename T, Provider ProviderT>
	const Matrix<T, ProviderT>& Cube<T, ProviderT>::GetMatrix(const std::size_t matrix) const noexcept
	{
		return _matrices[matrix];
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT>& Cube<T, ProviderT>::GetMatrix(const std::size_t matrix) noexcept
	{
		return _matrices[matrix];
	}
	template<typename T, Provider ProviderT>
	[[nodiscard]] Vector<T, ProviderT> Cube<T, ProviderT>::AsVector() noexcept
	{
		return Vector<T, ProviderT>(_buffer);
	}

	template<typename T, Provider ProviderT>
	[[nodiscard]] T Cube<T, ProviderT>::operator[](const std::size_t i) const noexcept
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
	[[nodiscard]] T& Cube<T, ProviderT>::operator[](const std::size_t i) noexcept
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
	[[nodiscard]] T Cube<T, ProviderT>::operator()(const std::size_t i, const std::size_t j, const std::size_t k) const noexcept
	{
		if constexpr (!OnHost<ProviderT>())
		{
			// you should never use this when on device,
			// you need to write a kernel or use some predefined operation
			std::abort();
		}
		assert(i < _buffer.nRows);
		assert(j < _buffer.nCols);
		return _buffer.GetPointer()[i + _buffer.nRows * (j + k * _buffer.nCols)];
	}
	template<typename T, Provider ProviderT>
	[[nodiscard]] T& Cube<T, ProviderT>::operator()(const std::size_t i, const std::size_t j, const std::size_t k) noexcept
	{
		if constexpr (!OnHost<ProviderT>())
		{
			// you should never use this when on device,
			// you need to write a kernel or use some predefined operation
			std::abort();
		}
		assert(i < _buffer.nRows);
		assert(j < _buffer.nCols);
		return _buffer.GetPointer()[i + _buffer.nRows * (j + k * _buffer.nCols)];
	}

	// initializers
	template<typename T, Provider ProviderT>
	template<typename U>
	constexpr Cube<T, ProviderT>& Cube<T, ProviderT>::CopyFrom(U&& rhs) noexcept
	{
		if constexpr (std::is_base_of_v<detail::Buffer<ProviderT, Domain>, std::decay_t<U>>)
			Base::CopyFrom(_buffer, rhs._buffer);
		else
			Base::CopyFrom(_buffer, rhs);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Cube<T, ProviderT>& Cube<T, ProviderT>::Fill(const T value) noexcept
	{
		Base::Fill(_buffer, value);
		return *this;
	}

	template<typename T, Provider ProviderT>
	constexpr Cube<T, ProviderT>& Cube<T, ProviderT>::LinSpace(const T x0, const T x1) noexcept
	{
		Base::LinSpace(_buffer, x0, x1);
		return *this;
	}

	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::SetMatrix(const Matrix<T, ProviderT>& columnWiseMatrix, const std::size_t matrix) noexcept
	{
		_matrices[matrix].CopyFrom(columnWiseMatrix);
	}

	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::SetColumn(const Vector<T, ProviderT>& columnVector, const std::size_t column, const std::size_t matrix) noexcept
	{
		_matrices[matrix].Column(column).CopyFrom(columnVector);
	}

	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::KroneckerProduct(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Base::BatchedTransposedKroneckerProduct(out.GetBuffer(), lhs.GetBuffer(), rhs.GetBuffer(), alpha);
	}
	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::AccumulateKroneckerProduct(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha)
	{
		assert(lhs.nRows() == out.nRows());
		assert(out.nCols() == rhs.nRows());
		for (size_t k = 0; k < lhs.nCols(); ++k)
			Base::KroneckerProduct(out.GetBuffer(), lhs.Column(k).GetBuffer(), rhs.Column(k).GetBuffer(), alpha);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> Cube<T, ProviderT>::BatchedMultiply(const Cube& rhs) const noexcept
	{
		Cube<T, ProviderT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs);
		return out;
	}

	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::BatchedMultiply(Cube& out, const Cube& rhs) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(Cols() == rhs.Rows());
		assert(out.Cols() == rhs.Cols());
		assert(rhs.Matrices() == Matrices());
		Base::BatchedMultiply(out.GetBuffer(), _buffer, rhs.GetBuffer(), Rows() * Cols(), rhs.Rows() * rhs.Cols(), MatrixOperation::None, MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> Cube<T, ProviderT>::BatchedMultiply(const Matrix<T, ProviderT>& rhs) const noexcept
	{
		Cube<T, ProviderT> out(Rows(), rhs.Cols(), Matrices());
		BatchedMultiply(out, rhs);
		return out;
	}

	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::BatchedMultiply(Cube& out, const Matrix<T, ProviderT>& rhs) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(Cols() == rhs.Rows());
		assert(out.Cols() == rhs.Cols());

		buffer::MemoryCube<ProviderT, Domain> rhsCube(rhs.GetBuffer());
		Base::BatchedMultiply(out.GetBuffer(), _buffer, rhsCube, Rows() * Cols(), 0, MatrixOperation::None, MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Cube<T, ProviderT>::BatchedDot(const Matrix<T, ProviderT>& rhs) const noexcept
	{
		Matrix<T, ProviderT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}
	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::BatchedDot(Matrix<T, ProviderT>& out, const Matrix<T, ProviderT>& rhs) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(out.Cols() == rhs.Cols());
		assert(out.Cols() == rhs.Cols());
		assert(Matrices() == rhs.Cols());
		Base::BatchedDot(out.GetBuffer(), _buffer, rhs.GetBuffer(), Rows() * Cols(), rhs.Rows(), MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Cube<T, ProviderT>::BatchedDot(const Vector<T, ProviderT>& rhs) const noexcept
	{
		Matrix<T, ProviderT> out(Rows(), Matrices());
		BatchedDot(out, rhs);
		return out;
	}
	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::BatchedDot(Matrix<T, ProviderT>& out, const Vector<T, ProviderT>& rhs) const noexcept
	{
		assert(out.Rows() == Rows());
		assert(out.Cols() == Matrices());

		buffer::MemoryTile<ProviderT, Domain> rhsBuffer(rhs.GetBuffer());
		Base::BatchedDot(out.GetBuffer(), _buffer, rhsBuffer, Rows() * Cols(), 0, MatrixOperation::None, T(1), T(0));
	}

	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Cube<T, ProviderT>::CubeWiseSum() const noexcept
	{
		Matrix<T, ProviderT> ret(Rows(), Cols(), 0.0);
		CubeWiseSum(ret);

		return ret;
	}
	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::CubeWiseSum(Matrix<T, ProviderT>& out) const noexcept
	{
		for (size_t k = 0; k < Matrices(); ++k)
		{
			assert(out.Rows() == _matrices[k].Rows());
			assert(out.Cols() == _matrices[k].Cols());
			out += _matrices[k];
		}
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>& Cube<T, ProviderT>::RandomUniform(const unsigned seed) noexcept
	{
		Base::RandomUniform(_buffer, seed);
		return *this;
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT>& Cube<T, ProviderT>::RandomGaussian(const unsigned seed) noexcept
	{
		Base::RandomGaussian(_buffer, seed);
		return *this;
	}

	// Extra
	template<typename T, Provider ProviderT>
	int Cube<T, ProviderT>::AbsoluteMinimumIndex() const noexcept
	{
		return Base::AbsoluteMinimumIndex(_buffer);
	}
	template<typename T, Provider ProviderT>
	int Cube<T, ProviderT>::AbsoluteMaximumIndex() const noexcept
	{
		return Base::AbsoluteMaximumIndex(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Cube<T, ProviderT>::AbsoluteMinimum() const noexcept
	{
		return Base::AbsoluteMinimum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Cube<T, ProviderT>::AbsoluteMaximum() const noexcept
	{
		return Base::AbsoluteMaximum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Cube<T, ProviderT>::Minimum() const noexcept
	{
		return Base::Minimum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Cube<T, ProviderT>::Maximum() const noexcept
	{
		return Base::Maximum(_buffer);
	}
	template<typename T, Provider ProviderT>
	T Cube<T, ProviderT>::Sum() const noexcept
	{
		return Base::Sum(_buffer);
	}


	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> Cube<T, ProviderT>::operator*(const Cube& rhs) const noexcept
	{
		return BatchedMultiply(rhs);
	}
	template<typename T, Provider ProviderT>
	Matrix<T, ProviderT> Cube<T, ProviderT>::operator*(const Matrix<T, ProviderT>& rhs) const noexcept
	{
		return BatchedDot(rhs);
	}

	// serialization
	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::ToBinaryFile(const std::filesystem::path& file, const bool compressed, const std::string& mode) const noexcept
	{
		const auto cube = Get();
		if (!compressed)
			npypp::Save(file.c_str(), cube, { Rows(), Cols(), Matrices() }, mode);
		else
			npypp::SaveCompressed(file.c_str(), cube, { Rows(), Cols(), Matrices() }, mode);
	}
	template<typename T, Provider ProviderT>
	void Cube<T, ProviderT>::FromBinaryFile(const std::filesystem::path& file, const bool compressed, const bool useMemoryMapping) noexcept
	{
		npypp::MultiDimensionalArray<T> cube;
		if (!compressed)
			cube = npypp::LoadFull<T>(file.c_str(), useMemoryMapping);
		else
			cube = npypp::LoadCompressedFull<T>(file.c_str()).begin()->second;

		assert(cube.shape.size() == 3);
		*this = Cube<T, ProviderT>(cube.data, cube.shape[0], cube.shape[1], cube.shape[2]);
	}

	// static API
	template<typename OStream, typename T, Provider ProviderT>
	[[nodiscard]] OStream& operator<<(OStream& os, const Cube<T, ProviderT>& c)
	{
		const auto cube = c.Get();

		for (std::size_t k = 0; k < c.Matrices(); ++k)
		{
			for (std::size_t i = 0; i < c.Rows(); ++i)
			{
				for (std::size_t j = 0; j < c.Cols(); ++j)
					os << cube[i + c.Rows() * (j + k * c.Cols())] << ",";
				os << "\n";
			}
			os << "\n";
		}

		return os;
	}

	template<typename T, Provider ProviderT>
	constexpr Cube<T, ProviderT> LinSpace(const T x0, const T x1, const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices) noexcept
	{
		Cube<T, ProviderT> ret(nRows, nCols, nMatrices);
		ret.LinSpace(x0, x1);
		return ret;
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> RandomUniform(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices, const unsigned seed) noexcept
	{
		Cube<T, ProviderT> ret(nRows, nCols, nMatrices);
		ret.RandomUniform(seed);
		return ret;
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> RandomGaussian(const std::size_t nRows, const std::size_t nCols, const std::size_t nMatrices, const unsigned seed) noexcept
	{
		Cube<T, ProviderT> ret(nRows, nCols, nMatrices);
		ret.RandomGaussian(seed);
		return ret;
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> KroneckerProduct(const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Cube<T, ProviderT> ret(lhs.Rows(), rhs.Rows(), rhs.Cols(), 0.0);
		KroneckerProduct(ret, lhs, rhs, alpha);

		return ret;
	}

	template<typename T, Provider ProviderT>
	void KroneckerProduct(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Matrix<T, ProviderT>& rhs, const T alpha) noexcept
	{
		Cube<T, ProviderT>::KroneckerProduct(out, lhs, rhs, alpha);
	}

	template<typename T, Provider ProviderT>
	Cube<T, ProviderT> BatchedMultiply(const Matrix<T, ProviderT>& lhs, const Cube<T, ProviderT>& rhs) noexcept
	{
		Cube<T, ProviderT> out(lhs.Rows(), rhs.Cols(), rhs.Matrices());
		BatchedMultiply(out, lhs, rhs);
		return out;
	}

	template<typename T, Provider ProviderT>
	void BatchedMultiply(Cube<T, ProviderT>& out, const Matrix<T, ProviderT>& lhs, const Cube<T, ProviderT>& rhs) noexcept
	{
		assert(out.Rows() == lhs.Rows());
		assert(lhs.Cols() == rhs.Rows());
		assert(out.Cols() == rhs.Cols());
		assert(rhs.Matrices() == out.Matrices());

		buffer::MemoryCube<ProviderT, DomainTypeTraits<T>::Domain> lhsCube(lhs.GetBuffer());
		detail::Buffer<ProviderT, DomainTypeTraits<T>::Domain>::BatchedMultiply(out.GetBuffer(), lhsCube, rhs.GetBuffer(), 0, rhs.Rows() * rhs.Cols(), MatrixOperation::None, MatrixOperation::None,
																				1.0, 0.0);
	}

	template<typename T, Provider ProviderT>
	constexpr Cube<T, ProviderT> ZerosLike(const Cube<T, ProviderT>& rhs) noexcept
	{
		return Cube<T, ProviderT>(rhs.Rows(), rhs.Cols(), T(0));
	}
	template<typename T, Provider ProviderT>
	constexpr Cube<T, ProviderT> EmptyLike(const Cube<T, ProviderT>& rhs) noexcept
	{
		return Cube<T, ProviderT>(rhs.Rows(), rhs.Cols());
	}
}	 // namespace la
