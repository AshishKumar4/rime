mod common;
use rime_facts::TargetSm;
use rime_ptx::codegen::{attention::*, loops, gemm::*, recurrence::*, reduction::ReductionIoDType, legalize::NvidiaTargetFacts, ir::{GeneratedKernel, MmaDType}};
use rime_ptx::codegen::recurrence::chunk_fwd::{emit_recurrence_chunk_fwd_h_ptx,emit_recurrence_chunk_fwd_o_ptx,emit_recurrence_chunk_fwd_wu_ptx,emit_recurrence_chunk_wu_bwd_ptx};
use rime_runtime::{BufferDType as D,Gpu,Stream,Tensor,Scalar};
use std::io::Write;
use std::path::PathBuf;

struct Launch { gpu: Gpu, stream: Stream, sm: TargetSm, path: PathBuf }
impl Launch {
 fn tensor(&mut self,ty: D, shape: &[u64], seed: usize) -> Tensor {
    let vals: Vec<_> = (0..shape.iter().product::<u64>() as usize).map(|i| (((i*31+i/13+seed*7)%31) as f32-15.)/128.).collect();
    if ty == D::Bf16 {
       let bits:Vec<_>=vals.iter().map(|v|(v.to_bits()>>16) as u16).collect();
       self.gpu.from_host(&mut self.stream,ty,shape,&bits).unwrap()
    } else { self.gpu.from_host(&mut self.stream,ty,shape,&vals).unwrap() }
 }
 fn zero(&mut self,ty:D, shape:&[u64])->Tensor { self.gpu.zeros(&mut self.stream,ty,shape).unwrap() }
 fn run(&mut self,k:GeneratedKernel,ins:&[&Tensor],outs:&[&Tensor],scalars:&[Scalar]) {
    assert_eq!(rime_ptx::codegen::abi::compute_ptx_blake3(&k.ptx_text), k.formal_abi.ptx_blake3);
    std::fs::write(self.path.with_extension("ptx"),&k.ptx_text).unwrap();
    if std::env::var_os("DUMP").is_some() {return;}
    let kernel=common::load(&self.gpu,&k);
    self.stream.run(kernel.launch(ins,outs,scalars).unwrap()).unwrap();
    let mut data = std::io::BufWriter::new(std::fs::File::create(self.path.with_extension("raw")).unwrap());
    for out in outs {
        if out.contract().dtype == D::Bf16 {
            for x in out.to_host::<u16>(&mut self.stream).unwrap() {data.write_all(&x.to_le_bytes()).unwrap();}
        } else {
            for x in out.to_host::<u32>(&mut self.stream).unwrap() {data.write_all(&x.to_le_bytes()).unwrap();}
        }
    }
    data.flush().unwrap();
 }
 fn attention(&mut self, mode:&str,d:u64) {
    let (q,h,hk,k) = if mode=="decode" {(1,16,2,4096)} else {(1024,8,2,1024)};
    let fwd=mode=="fwd";
    let req=AttentionPlanRequest {
        kind:if mode=="decode" {AttentionScheduleKind::DecodeDirect} else if fwd {AttentionScheduleKind::PrefillForward} else {AttentionScheduleKind::PrefillBackward},
        batch:1, dtype:MmaDType::Bf16,seq_q:q as u32,seq_kv:k as u32,num_q_heads:h as u32,num_kv_heads:hk as u32,head_dim:d as u32,value_dim:d as u32,
        page_size:0,mask:if mode=="decode" {AttentionMask::Full} else {AttentionMask::Causal},softcap:false,has_sinks:false,has_doc_ids:false,accurate:false,uses_pdl:false,
        requested_block_q:0,requested_block_kv:0,requested_stages:0,requested_splits:0,keeps_probabilities:false,staged_key_bytes:0,values_in_key:false,makes:GRADIENTS_MADE,split_grads:false,
    };
    let query=self.tensor(D::Bf16,&[1,q,h,d],1);
    let key=self.tensor(D::Bf16,&[1,k,hk,d],2);
    let value=self.tensor(D::Bf16,&[1,k,hk,d],5);
    let scale=Scalar::F32(std::f32::consts::LOG2_E/(d as f32).sqrt());
    let sums=self.zero(D::F32,&[1,h,q]);
    if mode=="decode" {
      let spec=FlashDecodeSpec{target_sm:self.sm,io_dtype:ReductionIoDType::Bf16,req,kv_head_major_pages:false,has_spans:false};
      let len=self.gpu.from_host(&mut self.stream,D::S32,&[1],&[k as i32]).unwrap();
      let y=self.zero(D::Bf16,&[1,1,h,d]);
      self.run(emit_flash_decode_direct_ptx(spec).unwrap(),&[&query,&key,&value,&len],&[&y,&sums],&[scale,Scalar::F32(0.)]);
      return;
    }
    let p=derive_attention_plan(req,NvidiaTargetFacts::for_sm(self.sm).unwrap()).unwrap();
    let kern=emit_attention_ptx(&AttentionCodegenSpec{
      symbol:format!("rime_attn_{mode}_{d}"),target_sm:self.sm,direction:if fwd{AttentionDirection::Forward}else{AttentionDirection::BackwardDkvDq},dtype:MmaDType::Bf16,
      block_q:p.block_q,block_kv:p.block_kv,head_dim:d as u32,value_dim:d as u32,stages:p.stages,cluster_ctas:p.cluster_ctas,allow_nonportable_cluster:false,
      uses_cta_group_2:p.uses_cta_group_2,uses_pdl:false,mask:AttentionMask::Causal,softcap:false,gqa_ratio:(h/hk) as u32,swizzle:p.swizzle,
      surface:AttentionSurface{layout:AttentionLayout::Bshd,heads:h as u32,..Default::default()},kv_splits:1,packed_heads:1,
    }).unwrap();
    let y=self.zero(D::F32,&[1,q,h,d]);
    let tail=self.zero(D::F32,&[1,h,q]);
    if fwd {self.run(kern,&[&query,&key,&value],&[&y,&sums,&tail],&[scale]);}
    else {
        let cot=self.tensor(D::Bf16,&[1,q,h,d],7);
        let along=self.zero(D::F32,&[1,h,q]);
        let dk=self.zero(D::F32,&[1,k,hk,d]);
        let dv=self.zero(D::F32,&[1,k,hk,d]);
        self.run(kern,&[&query,&key,&value,&cot,&sums,&tail,&along,&y],&[&y,&dk,&dv],&[scale]);
    }
 }
 fn products(&mut self, mode:&str) {
   let (m,n,k,g)=(1024,1024,512,4);
   let a=self.tensor(D::Bf16,&[m,k],5);
   let b=self.tensor(D::Bf16,&[n,k],7);
   let y=self.zero(D::F32,&[m,n]);
   if mode=="dense" {self.run(common::gemm(self.sm,[m,n,k]),&[&a,&b],&[&y],&[]);return;}
   let spec=GroupedGemmSpec{target_sm:self.sm,req:GemmPlanRequest{kind:if mode=="gmm" {GemmKernelKind::GroupedGmm} else {GemmKernelKind::GroupedTgmm},groups:g as u32,..common::dense(MmaDType::Bf16,[m,n,k])},b_kn:false,b_parts:1,epilogue_scales:GemmEpilogueScales::default(),input_tiled_scales:false,round_pre_act:false};
   let offsets=self.gpu.from_host(&mut self.stream,D::S32,&[g+1],&[0i32,128,352,640,1024]).unwrap();
   if mode=="gmm" {
       let w=self.tensor(D::Bf16,&[g,n,k],9);
       self.run(emit_grouped_gmm_ptx(spec).unwrap(),&[&a,&w,&offsets],&[&y],&[]);
   } else {
       let dy=self.tensor(D::Bf16,&[m,n],9);
       let dw=self.zero(D::F32,&[g,n,k]);
       self.run(emit_grouped_tgmm_ptx(spec).unwrap(),&[&dy,&a,&offsets],&[&dw],&[]);
   }
 }
 fn rec(&mut self,mode:&str,stage:&str) {
   let (b,t,hk,hv,d) = if mode=="gdn" {(1,512,16,32,128)} else {(1,256,16,16,128)};
   let decay=if mode=="gdn" {DecayKind::PerHead}else{DecayKind::PerKeyDim};
   let spec=|kind|ChunkRecurrenceBwdSpec{requested_key_heads:hk as u32,token_tape:!matches!(kind,RecurrenceKernelKind::ChunkIntra),..ChunkRecurrenceBwdSpec::plain(self.sm,ReductionIoDType::Bf16,RecurrencePlanRequest{kind,dtype:MmaDType::Bf16,decay,delta_rule:true,batch:b as u32,seq_len:t as u32,num_heads:hv as u32,key_dim:d as u32,value_dim:d as u32,conv_width:0,has_skip:false,has_state_in:false,has_state_out:false,has_silu:false,has_bias:false,accurate:false,uses_pdl:false,requested_chunk_size:64,requested_value_block:0})};
   use RecurrenceKernelKind::*;
   let code=match stage {
      "wu"=>emit_recurrence_chunk_fwd_wu_ptx(spec(ChunkIntra)).unwrap(),
      "h"=>emit_recurrence_chunk_fwd_h_ptx(spec(ChunkState)).unwrap(),
      "o"=>emit_recurrence_chunk_fwd_o_ptx(spec(ChunkOutput)).unwrap(),
      "dqdh"=>emit_recurrence_chunk_bwd_dq_dh_ptx(spec(ChunkBwdDqDh)).unwrap(),
      "wy"=>emit_recurrence_chunk_bwd_wy_key_ptx(spec(ChunkBwdWyKey)).unwrap(),
      "wub"=>emit_recurrence_chunk_wu_bwd_ptx(spec(ChunkIntra)).unwrap(),
      _=>unreachable!()
   };
   let gs=if mode=="gdn" {vec![b,t,hv]}else{vec![b,t,hv,d]};
   let vv=[b,t,hv,d];let hh=[b,hv,t/64,d,d];
   let q=self.tensor(D::Bf16,&[b,t,hk,d],1);let k=self.tensor(D::Bf16,&[b,t,hk,d],2);
   let v=self.tensor(D::Bf16,&vv,3);let beta=self.tensor(D::F32,&[b,t,hv],4);let g=self.tensor(D::F32,&gs,5);
   let w=self.tensor(D::Bf16,&vv,6);let u=self.tensor(D::Bf16,&vv,7);let h=self.tensor(D::Bf16,&hh,8);
   let dh=self.tensor(D::Bf16,&hh,9);let dh0=self.zero(D::F32,&[b,hv,d,d]);let vn=self.tensor(D::Bf16,&vv,10);
   let o=self.tensor(D::Bf16,&vv,11);let tm=self.tensor(D::Bf16,&[b,t,hv,64],12);let dk=self.zero(D::Bf16,&vv);
   let dv=self.tensor(D::Bf16,&vv,13);let dq=self.zero(D::Bf16,&vv);let dw=self.tensor(D::Bf16,&vv,14);
   let db=self.zero(D::F32,&[b,t,hv]);let dg=self.zero(D::F32,&gs);
   match stage {
      "wu"=>self.run(code,&[&k,&v,&beta,&g],&[&w,&u,&tm],&[]),
      "h"=>self.run(code,&[&k,&w,&u,&g],&[&h,&vn],&[]),
      "o"=>self.run(code,&[&q,&k,&vn,&h,&g],&[&o],&[]),
      "dqdh"=>self.run(code,&[&q,&k,&o,&w,&g],&[&dh,&dh0,&dv],&[]),
      "wy"=>self.run(code,&[&q,&k,&vn,&o,&h,&dh,&dv,&g],&[&dq,&dk,&dw,&dg],&[]),
      "wub"=>self.run(code,&[&k,&v,&beta,&g,&tm,&dw,&u],&[&dk,&dv,&db,&dg],&[]),
      _=>unreachable!()
   }
 }
}
#[test]
fn launch() {
 let gpu=Gpu::open(0).unwrap();let stream=gpu.stream().unwrap();
 let sm=match gpu.context().compute_capability().unwrap() {(10,3)=>TargetSm::Sm103a,(10,0)=>TargetSm::Sm100a,(9,0)=>TargetSm::Sm90a,other=>panic!("{other:?}")};
 let mut p=Launch{gpu,stream,sm,path:std::env::var("OUT").unwrap().into()};
 let name=std::env::var("CASE").unwrap();
 match name.as_str() {
    "dense"|"gmm"|"tgmm"=>p.products(&name),
    "rows"=>{
        let x=p.tensor(D::F32,&[1024,2560],9);let y=p.zero(D::F32,&[1024,2560]); let ms=p.zero(D::F32,&[1024]);
        p.run(common::rmsnorm(sm,ReductionIoDType::F32,2560),&[&x],&[&y,&ms],&[Scalar::F32(1e-5)]);
    }
    "loops"=>{
        use loops::{Loops,Buffer,Part,Node,Ty,Index,Store,Binary};
        let n=1048576;let b=Buffer{ty:Ty::F32,count:n};
        let k=Loops{inputs:vec![b],outputs:vec![b],parts:vec![Part{dims:vec![n],nodes:vec![Node::Load{input:0,at:Index::dim(0)},Node::Const(Ty::F32,1f32.to_bits().into()),Node::Binary(Binary::Add,0,1)],fold:None,stores:vec![Store::new(0,Index::dim(0),2)]}],in_place:vec![],scalars:vec![]};
        let x=p.tensor(D::F32,&[n],3);let y=p.zero(D::F32,&[n]);p.run(loops::emit(&k,sm).unwrap(),&[&x],&[&y],&[]);
    }
    _=>{let (kind,dim)=name.split_once('_').unwrap();if matches!(kind,"gdn"|"kda"){p.rec(kind,dim)}else{p.attention(kind,dim.parse().unwrap())}}
 }
}
