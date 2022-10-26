
#include "SparseVector.h"

int main()
{
	using SV = la::SparseVector<float, la::Provider::Mkl>;
	SV v;

	std::vector<SV::SparseKeyValuePair> pairs;
	pairs.emplace_back(1, 2.0);
	pairs.emplace_back(10, 4.0);
	pairs.emplace_back(12, 1.0);
	v = SV(pairs, 20);
	std::cout << v << std::endl;

	la::Vector<float, la::Provider::Mkl> u(v.Size(), 10);
	auto w = u + v;
	std::cout << w << std::endl;
}
