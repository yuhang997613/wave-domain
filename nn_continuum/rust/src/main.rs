//! nn_continuum — 自检 + 跨语言一致性输出 (rust_out.json)
//! 运行: cargo run; 产物: nn_continuum/rust/rust_out.json

use nn_continuum::bloch;
use nn_continuum::dsl::{self, parse, lex};
use nn_continuum::kernel::KernelOS;
use nn_continuum::phenom;
use nn_continuum::qtm;

fn main() {
    // 1) 弦/布洛赫连续化往返不动点
    let (fid, arc, nt) = bloch::roundtrip_fidelity(&bloch::demo_gates(), 32);
    // 2) 唯象 Rabi π (V10 跨语言比对主指标)
    let rabi_pi_pop = phenom::rabi_pi_population();
    // 3) QTM 双解释
    let (p1d_h, p1c_h, fid_h, dual_h_ok) = qtm::experiment_h();
    let (p1d_x, p1c_x, dual_x_ok) = qtm::experiment_rabi_pi();
    // 4) kernel-OS 校准
    let mut kos = KernelOS::new();
    let (gain, mean, _last, kos_ok) = kos.calibrate(0.85, 16);
    // 5) nnqs → QIS + 自解析不动点
    let prog = "qubit q0 @Q;\ndrive q0 rabi amp 3.14159265 dur 1.0;\nmeasure q0 -> c0;\nbarrier;\n";
    let stmts = parse(&lex(prog)).expect("parse prog");
    let ins = dsl::lower_to_qis(&stmts);
    let sp_ok = dsl::self_parse_fixed_point(dsl::SELF_SPEC);
    let qtm_dual_ok = dual_h_ok && dual_x_ok;
    let all_ok = fid > 1.0 - 1e-9 && (rabi_pi_pop - 1.0).abs() < 1e-6 && qtm_dual_ok && kos_ok && sp_ok;

    println!("== nn_continuum (Rust) ==");
    println!("[1] 弦往返      fidelity={fid:.9} arc={arc:.4} tokens={nt}");
    println!("[2] Rabi pi 脉冲 p1={rabi_pi_pop:.7}  (Python 比对基准)");
    println!("[3] QTM 双解释  H: p1d={p1d_h:.4} p1c={p1c_h:.4} fid={fid_h:.4} ok={dual_h_ok}");
    println!("                Xpi: p1d={p1d_x:.4} p1c={p1c_x:.4} ok={dual_x_ok}");
    println!("[4] kernel-OS  gain={gain:.4} mean={mean:.4} ok={kos_ok}");
    println!("[5] nnqs->QIS   ins={} last={:?} self_parse_ok={sp_ok}", ins.len(), ins.last().map(|x| x.0.clone()));
    println!("[6] 总体       ok={all_ok}");

    let json = format!(
        "{{\n  \"rabi_pi_pop\": {:.9},\n  \"roundtrip_fid\": {:.9},\n  \"arc\": {:.4},\n  \"tokens\": {},\n  \"p1_h_discrete\": {:.4},\n  \"p1_h_continuous\": {:.4},\n  \"fid_h\": {:.4},\n  \"p1_x_discrete\": {:.4},\n  \"p1_x_continuous\": {:.4},\n  \"kernel_gain\": {:.4},\n  \"kernel_mean\": {:.4},\n  \"self_parse_ok\": {},\n  \"qtm_dual_ok\": {},\n  \"all_ok\": {}\n}}\n",
        rabi_pi_pop, fid, arc, nt, p1d_h, p1c_h, fid_h, p1d_x, p1c_x, gain, mean, sp_ok, qtm_dual_ok, all_ok
    );
    let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("rust_out.json");
    std::fs::write(&out_path, json).expect("write rust_out.json");
    println!("wrote {}", out_path.display());
    std::process::exit(if all_ok { 0 } else { 1 });
}