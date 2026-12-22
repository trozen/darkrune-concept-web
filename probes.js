var count=32*16*32;var rays=64;var directions=new Float32Array(rays*4);for(let i=0;i<rays;i++){const y=(i+.5)*2/rays-1,r=Math.sqrt(1-y*y);directions.set([Math.cos(i*2.399963)*r,y,Math.sin(i*2.399963)*r,0],4*i)}function cpu(cells){const out=new Uint8ClampedArray(count*4);for(let i=0;i<count;i++){const x=i%32*6+3,y=(i>>5)%16*6+3,z=(i>>9)*6+3;let r=0,g=0,b=0,sky=0;for(let j=0;j<directions.length;j+=4){let visible=true;for(let t=2;t<58;t++){const u=Math.floor(x+t*directions[j]),v=Math.floor(y+t*directions[j+1]),w=Math.floor(z+t*directions[j+2]);if(u<0||u>=192||v<0||v>=96||w<0||w>=192)break;const k=4*(u+192*(v+96*w));if(cells[k+3]){r+=cells[k];g+=cells[k+1];b+=cells[k+2];visible=false;break}}if(visible)sky+=Math.max(0,directions[j+1])*4}out.set([r/rays,g/rays,b/rays,sky*255/rays],4*i)}return new Uint8Array(out.buffer)}var code=`
 @group(0) @binding(0) var<storage,read> cells:array<u32>;
 @group(0) @binding(1) var<storage,read> rays:array<vec4f>;
 @group(0) @binding(2) var<storage,read_write> probes:array<u32>;
 @compute @workgroup_size(64)
 fn main(@builtin(global_invocation_id) id:vec3u){
  let i=id.x;
  let p=vec3f(vec3u(i%32u,(i/32u)%16u,i/512u))*6.+3.;
  var sum=vec4f(0.);
  for(var j=0u;j<64u;j++){
   let dir=rays[j].xyz;
   var incoming=vec4f(0.,0.,0.,4.*max(dir.y,0.));
   for(var t=2;t<58;t++){
    let q=vec3i(floor(p+dir*f32(t)));
    if(any(q<vec3i(0))||any(q>=vec3i(192,96,192))){break;}
    let cell=cells[q.x+192*(q.y+96*q.z)];
    if(cell!=0u){incoming=vec4f(unpack4x8unorm(cell).rgb,0.);break;}
   }
   sum+=incoming;
  }
  probes[i]=pack4x8unorm(sum/64.);
 }`;async function gpu(adapter,cells){const device=await adapter.requestDevice();try{let input=function(data2){const buffer=device.createBuffer({size:data2.byteLength,usage:U.STORAGE|U.COPY_DST});device.queue.writeBuffer(buffer,0,data2);return buffer};const U=GPUBufferUsage;const size=count*4;const output=device.createBuffer({size,usage:U.STORAGE|U.COPY_SRC});const read=device.createBuffer({size,usage:U.MAP_READ|U.COPY_DST});const pipeline=await device.createComputePipelineAsync({layout:"auto",compute:{module:device.createShaderModule({code}),entryPoint:"main"}});const entries=[input(cells),input(directions),output].map((buffer,binding)=>({binding,resource:{buffer}}));const encoder=device.createCommandEncoder();const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries}));pass.dispatchWorkgroups(count/64);pass.end();encoder.copyBufferToBuffer(output,0,read,0,size);device.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ);const data=new Uint8Array(read.getMappedRange()).slice();read.unmap();if(!data.some(Boolean))throw Error("Empty lighting volume");return data}finally{device.destroy()}}self.onmessage=async({data:{cells,mode}})=>{try{const adapter=mode==="cpu"?null:await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});if(adapter&&(!adapter.info.isFallbackAdapter||mode==="gpu")){const field=await gpu(adapter,cells);if(mode==="gpu"){const ref=cpu(cells);const error=field.reduce((sum,v,i)=>sum+Math.abs(v-ref[i]),0)/field.length;if(error>.5)throw Error("Probe mismatch "+error)}self.postMessage({field,backend:"webgpu"});return}}catch(e){console.warn("Probe bake failed",String(e))}self.postMessage({field:cpu(cells),backend:"cpu"})};
