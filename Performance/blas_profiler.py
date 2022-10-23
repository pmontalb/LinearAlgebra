import argparse
import json
import glob
import matplotlib.pyplot as plt
import subprocess
import os


def get_args():
    parser = argparse.ArgumentParser(description='Compile, profile and plot BLAS provider routines')
    parser.add_argument("-bd", "--build_dir", type=str, help="Build directory", required=True)
    parser.add_argument("-p", "--preset", type=str,help="Preset, defaults to gcc-ofast-lto", default="gcc-ofast-lto")
    parser.add_argument("-b", "--build", action='store_true', help="If true, it builds the code")
    parser.add_argument("-r", "--run", action='store_true', help="If true, it runs the profiler")
    parser.add_argument("-pd", "--plot_dir", type=str, help="Directories where the performance jsons are")
    parser.add_argument("--plot", action='store_true', help="If true, it plots the profiler results")
    parser.add_argument("-s", "--save", action='store_true', help="If true, it saves the plots")
    return parser.parse_args()


def run(command):
    try:
        subprocess.run(command, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    except subprocess.CalledProcessError as err:
        print("err:{} | stdout={} | stderr={}".format(err, err.stdout, err.stderr))
        raise


def build(args):
    if not args.build:
        return

    print("running cmake...")
    run("cmake {} --preset={}".format(args.build_dir, args.preset))

    print("building...")
    run("ninja -C {}/cmake-build-{} MklBlasProfiler OpenBlasProfiler CublasProfiler".format(args.build_dir, args.preset))


def profile(args):
    if not args.run:
        return
    if not os.path.isdir(args.plot_dir):
        os.mkdir(args.plot_dir)

    print("running mkl profiler...")
    run("{}/cmake-build-{}/bin/MklBlasProfiler {}/mklblas".format(args.build_dir, args.preset, args.plot_dir))

    print("running OpenBlas profiler...")
    run("{}/cmake-build-{}/bin/OpenBlasProfiler {}/opblas".format(args.build_dir, args.preset, args.plot_dir))

    print("running cuBlas profiler...")
    run("{}/cmake-build-{}/bin/CublasProfiler {}/cublas".format(args.build_dir, args.preset, args.plot_dir))


def plot(args):
    plot_dir = args.plot_dir

    class Perf:
        def __init__(self):
            self.percentiles = []
            self.percentile_values = []
            self.scale = ""
            self.median = None
            self.stdev = None

        def from_json(self, json_file):
            with open(json_file, "r") as f:
                j = json.load(f)
                self.percentiles = sorted([float(x) for x in j["percentiles"].keys()])
                self.percentile_values = sorted([float(x) for x in j["percentiles"].values()])
                self.median = j["median"]
                self.stdev = j["stdev"]
                self.scale = j["scale"]

    def get_n(f):
        return int(f.split(".")[2])
    def get_n_vector(files):
        return list(sorted(set([get_n(x) for x in files])))

    for task in ["gemv", "gemm", "tgemm", "lu", "qr"]:
        mkl_files = glob.glob('{}/mklblas*.{}.*json'.format(plot_dir, task))
        open_blas_files = glob.glob('{}/opblas*.{}.*json'.format(plot_dir, task))
        cublas_files = glob.glob('{}/cublas*.{}.*json'.format(plot_dir, task))
        assert(len(mkl_files) == len(open_blas_files))
        assert(len(mkl_files) == len(cublas_files))

        N = get_n_vector(mkl_files)
        assert(len(N) == len(get_n_vector(open_blas_files)) and all([N[i] == get_n_vector(open_blas_files)[i] for i in range(len(N))]))
        assert(len(N) == len(get_n_vector(cublas_files)) and all([N[i] == get_n_vector(cublas_files)[i] for i in range(len(N))]))

        def plot_single(mkl, opblas, cublas, n):
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111)
            ax.plot(mkl.percentiles, mkl.percentile_values, '-xb', label="{} MKL".format(task))
            ax.plot(opblas.percentiles, opblas.percentile_values, '-xr', label="{} OpenBLAS".format(task))
            ax.plot(cublas.percentiles, cublas.percentile_values, '-xk', label="{} cuBlas".format(task))
            ax.set_xlabel("Percentiles")
            ax.set_ylabel(mkl.scale)
            ax.legend(loc='best')
            if args.save:
                plt.savefig("{}/{}_{}.pdf".format(plot_dir, task, n), format="pdf")

        mkl_perfs = {}
        open_blas_perfs = {}
        cublas_perfs = {}
        for f in mkl_files:
            mkl_file = f
            open_blas_file = f.replace("mkl", "op")
            assert(open_blas_file in open_blas_files)

            cublas_file = f.replace("mkl", "cu")
            assert(cublas_file in cublas_files)

            mkl_perf = Perf()
            mkl_perf.from_json(mkl_file)
            mkl_perfs[get_n(mkl_file)] = mkl_perf

            open_blas_perf = Perf()
            open_blas_perf.from_json(open_blas_file)
            open_blas_perfs[get_n(open_blas_file)] = open_blas_perf

            cublas_perf = Perf()
            cublas_perf.from_json(cublas_file)
            cublas_perfs[get_n(cublas_file)] = cublas_perf

            plot_single(mkl_perf, open_blas_perf, cublas_perf, get_n(mkl_file))

        def plot_multiple(mkl, opblas, cublas):
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111)

            def plot(x, label):
                ax.plot(N, [x[n].median for n in N], '-x', label=label)
                ax.fill_between(N, [x[n].median - x[n].stdev for n in N], [x[n].median + x[n].stdev for n in N], alpha=0.5)
            plot(mkl, "{} MKL".format(task))
            plot(opblas, "{} OpenBLAS".format(task))
            plot(cublas, "{} cuBlas".format(task))
            ax.set_xlabel("Dimension")
            ax.set_ylabel(mkl[N[0]].scale)
            ax.legend(loc='best')
            if args.save:
                plt.savefig("{}/{}_scale.pdf".format(plot_dir, task), format="pdf")
        plot_multiple(mkl_perfs, open_blas_perfs, cublas_perfs)

    if args.plot:
        plt.show()


def main():
    args = get_args()
    build(args)
    profile(args)
    plot(args)


if __name__ == "__main__":
    main()
