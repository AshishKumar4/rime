    {
        use crate::codegen::inst::{PtxBody,PtxStmt,PtxInst,ScalarOp};
        let mut first=kernel.clone();
        code.lower(&mut first);
        gvn::simplify(&mut code, facts);
        let mut second=kernel.clone();
        code.lower(&mut second);
        let a=first.body.stmts()?;
        let b=second.body.stmts()?;
        if a.len()==b.len() && second.reg_decls.len() <= kernel.reg_decls.len() {
        let mut groups=std::collections::BTreeMap::<String,Vec<usize>>::new();
        for (i,(x,y)) in a.iter().zip(b).enumerate() {
            if x==y {continue;}
            let class=match (x,y) {
                (PtxStmt::Op{inst:PtxInst::Scalar{op:orig,..},..},PtxStmt::Op{inst:PtxInst::Scalar{op:dest,..},..})=>format!("{orig:?}-{dest:?}"),
                _=>"mem".to_string(),
            };
            groups.entry(class).or_default().push(i);
        }
        for (what,ids) in groups {
            for only in [true,false] {
                let mut stmts=if only {a.to_vec()} else {b.to_vec()};
                for &i in &ids {stmts[i]=if only {b[i].clone()}else{a[i].clone()};}
                let mut snapshot=kernel.clone(); snapshot.body=PtxBody::from(stmts);
                let module=crate::codegen::ir::PtxModule {ptx_version:(9,0),target_sm:facts.target_sm,kernels:vec![snapshot],mma_throughput:false};
                let path=format!("{}/{}-{}-{what}.ptx",std::env::var("OUT").unwrap(),kernel.name,if only{"one"}else{"except"});
                std::fs::write(path,module.emit_text().unwrap()).unwrap();
            }
        }
    }
    }
