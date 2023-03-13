
namespace la
{
	// constructors
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(std::vector<SparseKeyValuePair>& keyValuePairs, const std::size_t denseSize) noexcept : Base(true), _denseSize(denseSize)
	{
		std::vector<int> indices(keyValuePairs.size());
		std::vector<T> values(keyValuePairs.size());

		for (std::size_t i = 0; i < keyValuePairs.size(); ++i)
		{
			indices[i] = static_cast<int>(keyValuePairs[i].denseIndex);
			values[i] = keyValuePairs[i].value;
		}

		_buffer.size = keyValuePairs.size();
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> idxBuffer { 0x0, _buffer.size };
		this->Alloc(idxBuffer);
		_buffer.indices = idxBuffer.pointer;

		Vector<int, ProviderT> tmpIdx(idxBuffer);
		tmpIdx.CopyFrom(indices);

		this->Alloc(_buffer);
		Vector<T, ProviderT> tmpValues(_buffer);
		tmpValues.CopyFrom(values);
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(const SparseVector& rhs) noexcept : Base(true), _denseSize(rhs._denseSize)
	{
		_buffer.size = rhs._buffer.size;
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> idxBuffer { 0x0, _buffer.size };
		this->Alloc(idxBuffer);
		_buffer.indices = idxBuffer.pointer;
		this->Alloc(_buffer);

		// copy values
		buffer::MemoryBuffer<ProviderT, Domain> tmpValues { _buffer.pointer, _buffer.size };
		Base::CopyFrom(tmpValues, buffer::MemoryBuffer<ProviderT, Domain> { rhs._buffer.pointer, rhs._buffer.size });

		// copy indices
		buffer::MemoryBuffer<ProviderT, MathDomain::Int> tmpIndices { _buffer.indices, _buffer.size };
		Base::CopyFrom(tmpIndices, buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.indices, rhs._buffer.size });
	}
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::SparseVector(SparseVector&& rhs) noexcept : Base(std::move(rhs)), _buffer(rhs._buffer)
	{
		rhs._buffer = {};
	}
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>& SparseVector<T, ProviderT>::operator=(const SparseVector& rhs) noexcept
	{
		// deallocate only if it's been previously allocated with different size
		bool needAlloc = _buffer.pointer == 0x0;
		if (!needAlloc && _buffer.size != rhs.Size())
		{
			needAlloc = true;
			this->~SparseVector();
		}

		_buffer.size = rhs.Size();

		if (needAlloc)
		{
			this->Alloc(_buffer);
			this->Alloc(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.indices, _buffer.size });
		}

		// copy values
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, Domain> { _buffer.pointer, _buffer.size }, buffer::MemoryBuffer<ProviderT, Domain> { rhs._buffer.pointer, rhs._buffer.size });

		// copy indices
		Base::CopyFrom(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.indices, _buffer.size }, buffer::MemoryBuffer<ProviderT, MathDomain::Int> { rhs._buffer.indices, rhs._buffer.size });
	}
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>& SparseVector<T, ProviderT>::operator=(SparseVector&& rhs) noexcept
	{
		// need to deallocate as we're taking over the rhs memory
		if (_buffer.pointer != 0x0)
			this->~SparseVector();

		Base::operator=(std::move(rhs));
		_buffer = rhs._buffer;
		_denseSize = rhs._denseSize;
		rhs._buffer = {};
		return *this;
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>::~SparseVector() noexcept
	{
		this->Free(_buffer);

		buffer::MemoryBuffer<ProviderT, MathDomain::Int> idxBuf{ _buffer.indices, _buffer.size };
		this->Free(idxBuf);
	}

	template<typename T, Provider ProviderT>
	std::vector<T> SparseVector<T, ProviderT>::Get() const noexcept
	{
		std::vector<T> ret(_denseSize, T(0));

		Vector<int, ProviderT> indexVector(buffer::MemoryBuffer<ProviderT, MathDomain::Int> { _buffer.indices, _buffer.size });
		auto indices = indexVector.Get();

		auto values = Base::Get(_buffer);

		for (std::size_t i = 0; i < indices.size(); ++i)
			ret[static_cast<std::size_t>(indices[i])] = values[i];

		return ret;
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> SparseVector<T, ProviderT>::AsDense() const noexcept
	{
		return { Get() };
	}

	// BLAS
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> SparseVector<T, ProviderT>::Add(const Vector<T, ProviderT>& rhs, const T alpha) const noexcept
	{
		assert(rhs.Size() == _denseSize);
		Vector<T, ProviderT> ret(rhs);
		Base::AddEqual(ret.GetBuffer(), _buffer, alpha);
		return ret;
	}

	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT> SparseVector<T, ProviderT>::Add(const SparseVector& rhs, const T alpha) noexcept
	{
		SparseVector ret(*this);
		ret.AddEqual(rhs, alpha);

		return ret;
	}
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>& SparseVector<T, ProviderT>::AddEqual(const SparseVector& rhs, const T alpha) noexcept
	{
		Base::AddEqual(_buffer, rhs._buffer, alpha);
		return *this;
	}
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT>& SparseVector<T, ProviderT>::Scale(const T alpha) noexcept
	{
		Base::Scale(_buffer, alpha);
		return *this;
	}

	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator+(const SparseVector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		return lhs.Add(rhs);
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator+(const Vector<T, ProviderT>& lhs, const SparseVector<T, ProviderT>& rhs) noexcept
	{
		return rhs.Add(lhs);
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator-(const SparseVector<T, ProviderT>& lhs, const Vector<T, ProviderT>& rhs) noexcept
	{
		Vector<T, ProviderT> minusRhs(rhs);
		minusRhs.Scale(T(-1));
		return lhs + minusRhs;
	}
	template<typename T, Provider ProviderT>
	Vector<T, ProviderT> operator-(const Vector<T, ProviderT>& lhs, const SparseVector<T, ProviderT>& rhs) noexcept
	{
		return rhs.Add(lhs, T(-1));
	}
	template<typename T, Provider ProviderT>
	SparseVector<T, ProviderT> operator+(const SparseVector<T, ProviderT>& lhs, const SparseVector<T, ProviderT>& rhs) noexcept
	{
		return lhs.Add(rhs);
	}

}	 // namespace la
