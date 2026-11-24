//! nnqs 迷你工具链 (Rust): 连续化词法 → nnqs 语句 → QIS-1 子集发射 + 自解析不动点
//! 与 python/toolchain.py + python/selfref.py 同族 (语法子集: qubit/drive/measure/barrier/meta)

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Id(String),
    Num(f64),
    Tag(String),
    Arrow,     // ->
    Op(char),  // = ; , ( ) { }
    Eof,
}

/// 词法: 数字(含负/小数), 标识符, @域标签, ->, 单字符算子
pub fn lex(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() { i += 1; continue; }
        if c == '/' && i + 1 < b.len() && b[i + 1] as char == '/' {
            while i < b.len() && b[i] as char != '\n' { i += 1; }
            continue;
        }
        if c == '#' {
            while i < b.len() && b[i] as char != '\n' { i += 1; }
            continue;
        }
        if c == '@' {
            let s = i + 1;
            i = s;
            while i < b.len() && (b[i] as char).is_ascii_alphabetic() { i += 1; }
            out.push(Tok::Tag(b[s..i].iter().map(|&x| x as char).collect::<String>()));
            continue;
        }
        if c == '-' && i + 1 < b.len() && b[i + 1] as char == '>' {
            out.push(Tok::Arrow);
            i += 2;
            continue;
        }
        if c.is_ascii_digit() || c == '-' || c == '.' {
            let s = i;
            while i < b.len()
                && ((b[i] as char).is_ascii_digit()
                    || (b[i] as char) == '.'
                    || (b[i] as char) == '-'
                    || (b[i] as char) == '+'
                    || (b[i] as char) == 'e'
                    || (b[i] as char) == 'E')
            {
                i += 1;
            }
            let txt: String = b[s..i].iter().map(|&x| x as char).collect();
            match txt.parse::<f64>() {
                Ok(v) => out.push(Tok::Num(v)),
                Err(_) => { for ch in txt.chars() { out.push(Tok::Op(ch)); } }
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || (b[i] as char) == '_') { i += 1; }
            out.push(Tok::Id(b[s..i].iter().map(|&x| x as char).collect::<String>()));
            continue;
        }
        if "=;,(){}".contains(c) { out.push(Tok::Op(c)); i += 1; continue; }
        i += 1; // 其余字符 (引号等) 跳过
    }
    out.push(Tok::Eof);
    out
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Meta { key: String, value: String },
    Qubit { name: String, domains: Vec<String> },
    Drive { qubit: String, kind: String, amp: f64, dur: f64, domain: String },
    Measure { qubit: String, target: String },
    Barrier,
}

pub fn parse(toks: &[Tok]) -> Result<Vec<Stmt>, String> {
    let mut i = 0;
    let mut out = Vec::new();
    while i < toks.len() {
        match &toks[i] {
            Tok::Eof => break,
            Tok::Id(kw) => match kw.as_str() {
                "meta" => {
                    let key = id_at(toks, i + 1)?;
                    let mut vals = Vec::new();
                    let mut j = i + 2;
                    while j < toks.len() && toks[j] != Tok::Op(';') { vals.push(tok_text(&toks[j])); j += 1; }
                    if j >= toks.len() { return Err("meta unterminated".into()); }
                    out.push(Stmt::Meta { key, value: vals.join(" ") });
                    i = j + 1;
                }
                "qubit" => {
                    let name = id_at(toks, i + 1)?;
                    let mut doms = Vec::new();
                    let mut j = i + 2;
                    while j < toks.len() && toks[j] != Tok::Op(';') {
                        if let Tok::Tag(t) = &toks[j] { doms.push(t.clone()); }
                        j += 1;
                    }
                    out.push(Stmt::Qubit { name, domains: doms });
                    i = j + 1;
                }
                "drive" => {
                    let qubit = id_at(toks, i + 1)?;
                    let kind = id_at(toks, i + 2)?;
                    let mut amp = std::f64::consts::PI;
                    let mut dur = 1.0;
                    let mut domain = "Q".to_string();
                    let mut j = i + 3;
                    while j < toks.len() && toks[j] != Tok::Op(';') {
                        if let Tok::Id(k) = &toks[j] {
                            if k == "amp" { if let Tok::Num(v) = toks[j + 1] { amp = v; } }
                            else if k == "dur" { if let Tok::Num(v) = toks[j + 1] { dur = v; } }
                            else if k == "domain" { if let Tok::Tag(t) = &toks[j + 1] { domain = t.clone(); } }
                        }
                        j += 1;
                    }
                    out.push(Stmt::Drive { qubit, kind, amp, dur, domain });
                    i = j + 1;
                }
                "measure" => {
                    let qubit = id_at(toks, i + 1)?;
                    if toks[i + 2] != Tok::Arrow { return Err("measure expects ->".into()); }
                    let target = id_at(toks, i + 3)?;
                    out.push(Stmt::Measure { qubit, target });
                    i += 5;
                }
                "barrier" => { out.push(Stmt::Barrier); i += 2; }
                other => return Err(format!("unknown keyword {other}")),
            },
            other => return Err(format!("unexpected token {other:?}")),
        }
    }
    Ok(out)
}

fn id_at(toks: &[Tok], idx: usize) -> Result<String, String> {
    match toks.get(idx) {
        Some(Tok::Id(s)) => Ok(s.clone()),
        Some(t) => Err(format!("expected id at {idx}, got {t:?}")),
        None => Err("unexpected eof".into()),
    }
}

fn tok_text(t: &Tok) -> String {
    match t {
        Tok::Id(s) => s.clone(),
        Tok::Num(v) => format!("{v}"),
        Tok::Tag(s) => format!("@{s}"),
        Tok::Arrow => "->".into(),
        Tok::Op(c) => c.to_string(),
        Tok::Eof => String::new(),
    }
}

/// QIS-1 v3.0 编码 (子集, 与 python QIS_TABLE 一致)
pub const QIS: [(&str, u32); 29] = [
    ("QQ", 0x00), ("QFT", 0x04), ("QWT", 0x08), ("QENT", 0x0C),
    ("WCONV", 0x10), ("WATT", 0x14), ("WPOOL", 0x18), ("WNORM", 0x1C),
    ("MSP", 0x20), ("MRT", 0x24), ("MAC", 0x28), ("MMA", 0x2C),
    ("TTC", 0x30), ("TTM", 0x34), ("TTQ", 0x38),
    ("POP_POE", 0x40), ("POP_PTR", 0x44), ("POP_PQC", 0x48),
    ("EMQ_RABI", 0x50), ("EMQ_CPMG", 0x54),
    ("BEQ", 0x60), ("BNE", 0x64), ("JMP", 0x68), ("JAL", 0x6C),
    ("LD", 0x70), ("ST", 0x74),
    ("BARRIER", 0xF0), ("NOP", 0xF1), ("HLT", 0xFF),
];

pub fn qis_code(name: &str) -> Option<u32> {
    QIS.iter().find(|(n, _)| *n == name).map(|(_, c)| *c)
}

/// 32-bit 编码: imm12[31:20] rs2[19:16] rs1[15:12] rd[11:8] op8[7:0]
pub fn encode(imm: i64, rs2: u32, rs1: u32, rd: u32, op: u32) -> u32 {
    ((imm as u32 & 0xFFF) << 20) | ((rs2 & 0xF) << 16) | ((rs1 & 0xF) << 12) | ((rd & 0xF) << 8) | (op & 0xFF)
}

/// nnqs → QIS-1 指令字流 (深后端: 驱动→EMQ_RABI(imm 量化), 测量→TTQ, barrier→BARRIER, 收尾 HLT)
pub fn lower_to_qis(stmts: &[Stmt]) -> Vec<(String, u32)> {
    let mut reg = 1u32;
    let mut out = Vec::new();
    for s in stmts {
        match s {
            Stmt::Qubit { .. } => { reg += 1; }
            Stmt::Drive { kind, amp, .. } => {
                let rd = reg.max(1);
                if kind == "rabi" || kind == "flux" || kind == "tunnel" {
                    let a17 = ((amp * 128.0).round() as i64).clamp(-2048, 2047);
                    out.push(("EMQ_RABI".into(), encode(a17, 0, rd, rd, qis_code("EMQ_RABI").unwrap())));
                } else {
                    out.push(("EMQ_CPMG".into(), encode(0, 0, rd, rd, qis_code("EMQ_CPMG").unwrap())));
                }
            }
            Stmt::Measure { .. } => {
                out.push(("TTQ".into(), encode(0, 0, reg.max(1), 15, qis_code("TTQ").unwrap())));
            }
            Stmt::Barrier => {
                out.push(("BARRIER".into(), encode(0, 0, 0, 0, qis_code("BARRIER").unwrap())));
            }
            Stmt::Meta { .. } => {}
        }
    }
    out.push(("HLT".into(), encode(0, 0, 0, 0, qis_code("HLT").unwrap())));
    out
}

/// 自我指涉: 自描述规格的自解析不动点
pub fn self_parse_fixed_point(spec: &str) -> bool {
    let canon = |toks: &[Tok]| -> Vec<String> {
        parse(toks).unwrap_or_default().iter().filter_map(|s| match s {
            Stmt::Meta { key, value } => Some(format!("meta {key} {value};")),
            _ => None,
        }).collect()
    };
    let c1 = canon(&lex(spec)).join("\n");
    let c2 = canon(&lex(&c1)).join("\n");
    c1 == c2
}

pub const SELF_SPEC: &str = "// rust 侧自描述子集\nmeta token id num tag arrow;\nmeta prod qubit ::= qubit id tag star semi;\nmeta prod drive ::= drive id id amp num dur num semi;\nmeta prod measure ::= measure id arrow id semi;\nmeta backend qis table EMQ_RABI 0x50 EMQ 5;\nmeta backend qis table TTQ 0x38 TOP 8;\nmeta backend qis table BARRIER 0xF0 SYS 1;\nmeta backend qis table HLT 0xFF SYS 1;\n";

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lexes_and_lowers() {
        let src = "qubit q0 @Q;\ndrive q0 rabi amp 3.14159265 dur 1.0;\nmeasure q0 -> c0;\nbarrier;\n";
        let stmts = parse(&lex(src)).unwrap();
        assert_eq!(stmts.len(), 4);
        let ins = lower_to_qis(&stmts);
        assert_eq!(ins.last().unwrap().0, "HLT");
        assert!(ins.iter().any(|(n, _)| n == "EMQ_RABI"));
    }
    #[test]
    fn self_ref_fixed_point() {
        assert!(self_parse_fixed_point(SELF_SPEC));
    }
}