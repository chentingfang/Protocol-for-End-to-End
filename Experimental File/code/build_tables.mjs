import fs from 'node:fs/promises';
import path from 'node:path';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const root=path.resolve(import.meta.dirname,'..');
for(let i=1;i<=3;i++){
  const spec=JSON.parse(await fs.readFile(path.join(root,'tables',`Table_${i}.json`),'utf8'));
  const wb=Workbook.create(),s=wb.worksheets.add(`Table ${i}`);
  const rows=spec.rows,n=rows.length,m=rows[0].length;
  s.showGridLines=false;
  s.getRangeByIndexes(0,0,n,m).values=rows;
  s.getRangeByIndexes(0,0,n,m).format.font={name:'Arial',size:11,color:'#000000'};
  s.getRangeByIndexes(0,0,n,m).format.verticalAlignment='center';
  s.getRangeByIndexes(0,0,n,m).format.rowHeight=31;
  s.getRangeByIndexes(0,0,1,m).format.font={name:'Arial',size:11,bold:true,color:'#000000'};
  s.getRangeByIndexes(0,0,1,m).format.rowHeight=44;
  s.getRangeByIndexes(0,0,1,m).format.wrapText=true;
  s.getRangeByIndexes(0,0,n,m).format.columnWidth=i===1?28:22;
  if(i===1){s.getRange(`B1:B${n}`).format.columnWidth=43;s.getRange(`C1:C${n}`).format.columnWidth=63;}
  if(i===2){s.getRange(`A1:A${n}`).format.columnWidth=8;s.getRange(`B1:B${n}`).format.columnWidth=31;s.getRangeByIndexes(0,2,n,m-2).format.columnWidth=20;}
  if(i===3){s.getRange(`A1:A${n}`).format.columnWidth=27;s.getRange(`E2:E${n}`).setNumberFormat('0.000');s.getRange(`F2:G${n}`).setNumberFormat('0.00');}
  s.getRangeByIndexes(n+2,0,1,1).values=[[spec.note]];
  s.getRangeByIndexes(n+2,0,1,m).merge();s.getRangeByIndexes(n+2,0,1,m).format.wrapText=true;s.getRangeByIndexes(n+2,0,1,m).format.rowHeight=64;
  if(i===3){
    const raw=JSON.parse(await fs.readFile(path.join(root,'results','summary.json'),'utf8'));
    const r=wb.worksheets.add('Estimates');r.showGridLines=false;
    const keys=['PSNR_mean','PSNR_sd','SSIM_mean','SSIM_sd','LPIPS_mean','LPIPS_sd','DOF_span_m','DOF_near_m','DOF_far_m','decoder_drop_dB','tail_loss_dB'];
    const matrix=[['Method',...keys],...Object.entries(raw).map(([k,v])=>[k,...keys.map(key=>v[key])])];
    r.getRangeByIndexes(0,0,matrix.length,matrix[0].length).values=matrix;
    r.getRangeByIndexes(0,0,matrix.length,matrix[0].length).format.font={name:'Arial',size:11};
    r.getRangeByIndexes(0,0,matrix.length,matrix[0].length).format.columnWidth=21;
    r.getRangeByIndexes(0,0,1,matrix[0].length).format.wrapText=true;r.getRangeByIndexes(0,0,1,matrix[0].length).format.rowHeight=44;
    r.getRangeByIndexes(1,1,matrix.length-1,matrix[0].length-1).setNumberFormat('0.000');
  }
  wb.recalculate();
  const check=await wb.inspect({kind:'table',range:`'Table ${i}'!A1:${String.fromCharCode(64+m)}${Math.min(n,8)}`,include:'values',tableMaxRows:8,tableMaxCols:8,maxChars:1500});
  console.log(check.ndjson);
  const preview=await wb.render({sheetName:`Table ${i}`,range:`A1:${String.fromCharCode(64+m)}${n+4}`,scale:1,format:'png'});
  await fs.writeFile(path.join(root,'qa',`Table_${i}_xlsx_preview.png`),new Uint8Array(await preview.arrayBuffer()));
  if(i===3){
    const rawPreview=await wb.render({sheetName:'Estimates',range:'A1:L6',scale:1,format:'png'});
    await fs.writeFile(path.join(root,'qa','Table_3_estimates_preview.png'),new Uint8Array(await rawPreview.arrayBuffer()));
  }
  const out=await SpreadsheetFile.exportXlsx(wb);await out.save(path.join(root,'tables',`Table_${i}.xlsx`));
  console.log('TABLE SAVED',i);
}
await fs.writeFile(path.join(root,'qa','table_export_status.json'),JSON.stringify({tables:3,export:'completed',verification:'see rendered previews and export audit'},null,2));
