
#include "ProfilerRunner.h"

int main(int argc, char** argv)
{
	std::string outPath;
	if (argc == 2)
		outPath = argv[1];
	else
		outPath = "/tmp/opblas";
	Run<la::Provider::OpenBlas>(outPath);
}



