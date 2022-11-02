
#pragma once

#ifndef NDEBUG
#define CHECK_LEAKS
#endif

#include <unordered_set>
#include <iostream>

namespace la
{
#ifdef CHECK_LEAKS
	namespace debug
	{
		class LeakChecker
		{
		private:
			LeakChecker() = default;
		public:
			~LeakChecker()
			{
				if (_allocatedPointers.empty())
					return;
				for (const auto ptr: _allocatedPointers)
					std::cerr << "LEAK: pointer[0x" << ptr << "] has never been deallocated" << std::endl;
				std::abort();
			}
			static LeakChecker& Instance() noexcept
			{
				static LeakChecker checker;
				return checker;
			}

			void Register(const std::uintptr_t pointer) noexcept
			{
				if (_allocatedPointers.find(pointer) != _allocatedPointers.end())
				{
					std::cerr << "ERROR: pointer[0x" << std::hex << pointer << "] was already allocated" << std::endl;
					std::abort();
				}
//				std::cout << "DEBUG: allocated pointer[0x" << std::hex << pointer << "]" << std::endl;
				_allocatedPointers.insert(pointer);
			}
			void Deregister(const std::uintptr_t pointer) noexcept
			{
				if (_allocatedPointers.find(pointer) == _allocatedPointers.end())
				{
					std::cerr << "ERROR: pointer[0x" << std::hex << pointer << "] was never allocated" << std::endl;
					std::abort();
				}
//				std::cout << "DEBUG: deallocated pointer[0x" << std::hex << pointer << "]" << std::endl;
				_allocatedPointers.erase(pointer);
			}
		private:
			std::unordered_set<std::uintptr_t> _allocatedPointers{};
		};
	}
#endif
}
