
#include "LuDenseSolver.h"
#include "QrDenseSolver.h"

#ifdef LA_USE_MKL
	#include "PardisoLuSparseSolver.h"
#endif

#include "ThomasTridiagonalSolver.h"
#include "LuTridiagonalSolver.h"

#ifdef LA_USE_CUDA
	#include "QrSparseSolver.h"
	#include "BatchedTridiagonalSolver.h"
#endif
