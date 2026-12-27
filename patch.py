from pathlib import Path

src = Path("tools/src/ggml/src/ggml-cuda/mmvq.cu")
original = Path("tools/mmvq.orig")
if not original.exists():
    original.write_bytes(src.read_bytes())
text = original.read_text()


def insert(marker, code):
    global text
    assert text.count(marker) == 1, marker
    text = text.replace(marker, code + "\n" + marker)


insert(
    "template <ggml_type type>\nstatic void mul_mat_vec_q_switch_ncols_dst(",
    Path("qwen75.cuh").read_text(),
)
insert(
    "    const bool has_ids = ids != nullptr;\n\n    if (has_ids && ncols_dst > 1)",
    r"""
    qwen_events timer(stream,ncols_x,nrows_x,ncols_dst,type);
    if constexpr (type == GGML_TYPE_Q4_0) {
        const int mode = qwen_mode();
        if (mode >= 1 && mode <= 6 && (mode != 3 || ncols_dst == 1) && cc == 750 && !ids && !mmvq_has_fusion(fusion) && type_dst == GGML_TYPE_F32 &&
            nchannels_dst == 1 && nsamples_dst == 1 && ncols_x == 2560 && stride_row_x == 80 &&
            nrows_x > 0 && nrows_x%4 == 0 && nrows_x == nrows_dst &&
            ncols_dst >= 1 && ncols_dst <= 2 && (mode != 2 || nrows_x >= 200000)) {
            const dim3 threads(32,4);
            const auto * x4 = (const block_q4_0 *)vx;
            const auto * y8 = (const block_q8_1 *)vy;
            if (ncols_dst == 2 && mode == 4)
                qwen75_verify<2><<<nrows_x/2,dim3(32,5),0,stream>>>(x4,y8,(float*)dst,stride_col_y,stride_col_dst);
            else if (ncols_dst == 2 && mode == 5)
                qwen75_verify<4><<<nrows_x/4,dim3(32,5),0,stream>>>(x4,y8,(float*)dst,stride_col_y,stride_col_dst);
            else if (ncols_dst == 2 && mode == 6)
                qwen75_verify<1><<<nrows_x,dim3(32,5),0,stream>>>(x4,y8,(float*)dst,stride_col_y,stride_col_dst);
            else if (ncols_dst == 1)
                qwen75<1,4><<<nrows_x/4,threads,0,stream>>>(x4,y8,(float*)dst,stride_col_y,stride_col_dst);
            else
                qwen75<2,4><<<nrows_x/4,threads,0,stream>>>(x4,y8,(float*)dst,stride_col_y,stride_col_dst);
            return;
        }
    }
""",
)
insert(
    "    const dim3 block_nums(nblocks, 1, 1);",
    "    qwen_events timer(stream,ncols_x,-int(nblocks*rpb),c_ncols_dst,type);",
)
src.write_bytes(text.encode())
