"""QTT implementation of the cylindrical Gross–Pitaevskii and BdG problems."""
module BdG_Project

using LinearAlgebra
using SpecialFunctions
using Printf
using Serialization
import FFTW

include("TTCore.jl")
include("TensorOps.jl")
include("StreamSVD.jl")
include("Spectral.jl")
include("GPE_TT.jl")
include("BdG_TT.jl")

export Accuracy
export setup, ground_state, build_bdg, diagonalize, save_result
export TT, MPO, tt_entry, mpo_entry

end
