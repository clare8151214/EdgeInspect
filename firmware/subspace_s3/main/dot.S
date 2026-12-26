// Signed INT8 dot product. Both vectors are aligned and padded to 16 bytes.
// Process pairs of vectors, combining each accumulation with the next load.
.section .iram1.edge_dot,"ax",@progbits
.align 4
.global edge_dot
.type edge_dot,@function
edge_dot:
    entry sp, 16
    ee.zero.accx
    srli a5, a4, 1
    loopnez a5, .Lpairs
        ee.vld.128.ip q0, a2, 16
        ee.vld.128.ip q1, a3, 16
        ee.vmulas.s8.accx.ld.ip q2, a2, 16, q0, q1
        ee.vld.128.ip q3, a3, 16
        ee.vmulas.s8.accx q2, q3
.Lpairs:
    bbci a4, 0, .Lend
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    ee.vmulas.s8.accx q0, q1
.Lend:
    movi a5, 0
    ee.srs.accx a2, a5, 0
    retw

// Multiply one float vector by a row-major matrix with a column count divisible
// by eight. Keep independent outputs in registers and accumulate in input order.
// a2: input, a3: 16-byte aligned matrix, a4: output, a5: rows, a6: columns
.section .iram1.edge_project,"ax",@progbits
.align 4
.global edge_project
.type edge_project,@function
edge_project:
    entry sp, 16
    movi a7, 0
    slli a8, a6, 2
    addi a8, a8, -16
.Lcolumns:
    mov a9, a2
    mov a10, a3
    wfr f0, a7
    wfr f1, a7
    wfr f2, a7
    wfr f3, a7
    wfr f4, a7
    wfr f5, a7
    wfr f6, a7
    wfr f7, a7
    loopnez a5, .Lrows
        lsip f8, a9, 4
        ee.ldf.128.ip f15, f14, f13, f12, a10, 16
        madd.s f0, f8, f12
        madd.s f1, f8, f13
        madd.s f2, f8, f14
        madd.s f3, f8, f15
        ee.ldf.128.ip f15, f14, f13, f12, a10, 0
        madd.s f4, f8, f12
        madd.s f5, f8, f13
        madd.s f6, f8, f14
        madd.s f7, f8, f15
        add a10, a10, a8
.Lrows:
    ssi f0, a4, 0
    ssi f1, a4, 4
    ssi f2, a4, 8
    ssi f3, a4, 12
    ssi f4, a4, 16
    ssi f5, a4, 20
    ssi f6, a4, 24
    ssi f7, a4, 28
    addi a3, a3, 32
    addi a4, a4, 32
    addi a6, a6, -8
    bnez a6, .Lcolumns
    retw

// Multiply a row-major INT8 matrix by one INT8 vector. Inputs are 16-byte
// aligned, with positive row count a5 and a6 groups of 128 bytes per row.
// Stream consecutive rows without returning through a register window per dot.
.section .iram1.edge_matvec,"ax",@progbits
.align 4
.global edge_matvec
.type edge_matvec,@function
edge_matvec:
    entry sp, 16
    movi a7, 0
.Lrow:
    mov a8, a3
    ee.zero.accx
    loopnez a6, .Lchunks
        .rept 2
        ee.vld.128.ip q0, a2, 16
        ee.vld.128.ip q1, a8, 16
        ee.vld.128.ip q2, a2, 16
        ee.vmulas.s8.accx.ld.ip q3, a8, 16, q0, q1
        ee.vld.128.ip q4, a2, 16
        ee.vmulas.s8.accx.ld.ip q5, a8, 16, q2, q3
        ee.vld.128.ip q6, a2, 16
        ee.vmulas.s8.accx.ld.ip q7, a8, 16, q4, q5
        ee.vmulas.s8.accx q6, q7
        .endr
.Lchunks:
    addi a5, a5, -1
    ee.srs.accx a9, a7, 0
    s32i a9, a4, 0
    addi a4, a4, 4
    bnez a5, .Lrow
    retw

// 64-element query reused for every key. One output per 64-byte row.
// a2: keys, a3: query, a4: INT32 results, a5: number of keys.
.section .iram1.edge_qk,"ax",@progbits
.align 4
.global edge_qk
.type edge_qk,@function
edge_qk:
    entry sp, 16
    ee.vld.128.ip q4, a3, 16
    ee.vld.128.ip q5, a3, 16
    ee.vld.128.ip q6, a3, 16
    ee.vld.128.ip q7, a3, 16
    movi a6, 0
    loopnez a5, .Lkeys
        ee.zero.accx
        ee.vld.128.ip q0, a2, 16
        ee.vld.128.ip q1, a2, 16
        ee.vmulas.s8.accx.ld.ip q2, a2, 16, q0, q4
        ee.vmulas.s8.accx.ld.ip q3, a2, 16, q1, q5
        ee.vmulas.s8.accx q2, q6
        ee.vmulas.s8.accx q3, q7
        ee.srs.accx a7, a6, 0
        s32i a7, a4, 0
        addi a4, a4, 4
.Lkeys:
    retw
