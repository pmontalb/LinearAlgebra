
#pragma once

#ifndef NDEBUG
#define CHECK_LEAKS
#endif

#include <cstdint>
#include <iostream>
#include <unordered_set>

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
				// LCOV_EXCL_START
				for (const auto ptr: _allocatedPointers)
					std::cerr << "LEAK: pointer[0x" << ptr << "] has never been deallocated" << std::endl;
				std::abort();
				// LCOV_EXCL_STOP
			}
			static LeakChecker& Instance() noexcept
			{
				static LeakChecker checker;
				return checker;
			}

			void Register(const std::uintptr_t pointer) noexcept
			{
				if (_allocatedPointers.find(pointer) != _allocatedPointers.end())
				// LCOV_EXCL_START
				{
					std::cerr << "ERROR: pointer[0x" << std::hex << pointer << "] was already allocated" << std::endl;
					std::abort();
				}
				// LCOV_EXCL_STOP
//				std::cout << "DEBUG: allocated pointer[0x" << std::hex << pointer << "]" << std::endl;
				_allocatedPointers.insert(pointer);
			}
			void Deregister(const std::uintptr_t pointer) noexcept
			{
				if (_allocatedPointers.find(pointer) == _allocatedPointers.end())
				// LCOV_EXCL_START
				{
					std::cerr << "ERROR: pointer[0x" << std::hex << pointer << "] was never allocated" << std::endl;
					std::abort();
				}
				if (_debug)
					std::cout << "DEBUG: deallocated pointer[0x" << std::hex << pointer << "]" << std::endl;
				// LCOV_EXCL_STOP

				_allocatedPointers.erase(pointer);
			}
		private:
			std::unordered_set<std::uintptr_t> _allocatedPointers{};
			static constexpr bool _debug = false;
		};
	}
#endif
}
