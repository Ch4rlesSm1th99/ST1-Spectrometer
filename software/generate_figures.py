"""Generate report figures from experimental data and original design images.

Figures 1–4 implemented; later figures can be added to FIGURES.
Run from the repository with: python software/generate_figures.py --figure 1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def figure_1(root, width_mm):
    assets = root / 'report' / 'assets'
    output = root / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    # Physical dimensions are proportional to width, to fit a full-width figure.
    fig = plt.figure(figsize=(width_mm/25.4, width_mm/25.4*1.18), facecolor='white')
    a = fig.add_axes([.055, .535, .89, .425])
    b = fig.add_axes([.055, .035, .89, .425])
    cad = Image.open(next(p for p in (assets / 'instrument_cad.png', assets / 'instrument_cad.webp') if p.is_file())).convert('RGB')
    photo = Image.open(next(p for p in (assets / 'instrument_photo.jpeg', assets / 'instrument_photo.jpg', assets / 'instrument_photo.webp') if p.is_file())).convert('RGB')
    # Coordinates are in the original image view, not reconstructed 3D geometry.
    a.imshow(cad, extent=(0,1664,913,0))
    a.set_xlim(0,1664); a.set_ylim(913,0); a.axis('off')
    b.imshow(photo, extent=(0,1408,1056,0))
    b.set_xlim(0,1408); b.set_ylim(970,80); b.axis('off')

    def ray(start, end, colour, linestyle='-'):
        # White stroke underlay for legibility on the dark baffles.
        a.annotate('', xy=end, xytext=start, arrowprops=dict(
            arrowstyle='-|>', color='white', lw=3.7, mutation_scale=11,
            linestyle=linestyle, shrinkA=0, shrinkB=0), zorder=5)
        a.annotate('', xy=end, xytext=start, arrowprops=dict(
            arrowstyle='-|>', color=colour, lw=1.9, mutation_scale=11,
            linestyle=linestyle, shrinkA=0, shrinkB=0), zorder=6)

    # The transmission LED is opposite the detector. The second LED is at 90 degrees.
    red, blue, green = '#C62828', '#1769AA', '#147D45'
    ray((593,164),(1035,379),red)
    ray((660,510),(914,323),blue)
    ray((910,344),(1030,402),green,'--')

    def label(ax, text, xy, pos, align='center'):
        ax.annotate(text, xy=xy, xytext=pos, ha=align, va='center', fontsize=8,
                    color='#151515', bbox=dict(boxstyle='round,pad=0.23', fc='white',
                        ec='#b0b0b0', lw=.45, alpha=.97),
                    arrowprops=dict(arrowstyle='-', color='#333333', lw=.8,
                                    shrinkA=3, shrinkB=2), zorder=8)

    label(a,'Cuvette holder',(924,235),(1115,113))
    label(a,'AS7343 sensor',(1040,350),(1350,170))
    label(a,'Optical baffle',(685,147),(285,118))
    label(a,'Light-shielding\nenclosure',(224,493),(165,713))
    label(b,'Cuvette holder',(497,391),(440,125))
    label(b,'AS7343 sensor\n(mounted at side)',(610,414),(720,215))
    label(b,'Transmission LED\nand baffle',(245,381),(205,181))
    label(b,'Scattering LED\nand baffle',(493,650),(254,725))
    label(b,'LED driver circuit',(987,615),(1001,900))
    label(b,'Raspberry Pi',(1263,352),(1263,111))
    fig.text(.055,.973,'(a) CAD design',fontsize=9,weight='bold',va='top')
    fig.text(.055,.481,'(b) Manufactured prototype',fontsize=9,weight='bold',va='bottom')
    handles=[Line2D([0],[0],color=red,lw=1.8,label='Transmission'),
             Line2D([0],[0],color=blue,lw=1.8,label='90° illumination'),
             Line2D([0],[0],color=green,lw=1.8,ls='--',label='Side-scattered light')]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.520),
               ncol=3,frameon=False,fontsize=7.5,handlelength=1.8,columnspacing=1.25)
    for extension in ('pdf','png'):
        fig.savefig(output / f'fig01_instrument.{extension}', dpi=600)
    plt.close(fig)
    print('Saved Figure 1 to', output)


# AS7343 typical peak wavelengths, ams OSRAM DS001046 v6-00, Fig. 7.
CHANNELS = ('f1','f2','fz','f3','f4','f5','fy','fxl','f6','f7','f8','nir')
WAVELENGTHS = np.array([405,425,450,475,515,550,555,600,640,690,745,855])


def figure_2(root, width_mm):
    import pandas as pd
    raw = root / 'experiments' / 'raw'
    output = root / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
                         'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,
                         'xtick.labelsize':7,'ytick.labelsize':7,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig, axes = plt.subplots(2, 2, figsize=(width_mm/25.4, width_mm/25.4*.84))
    fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.94,wspace=.38,hspace=.55)
    blue, orange, green, grey = '#1769AA','#D97706','#147D45','#626262'

    def load(session, pattern, note=None):
        found = []
        for path in sorted((raw/session).glob(pattern)):
            df = pd.read_csv(path).sort_values('sample')
            if note is not None and str(df['notes'].iloc[0]) != note:
                continue
            if df['saturated_any'].astype(str).str.lower().isin(['true','1','yes']).any():
                raise ValueError('Saturated diagnostic acquisition: '+str(path))
            found.append(df)
        if len(found) != 1:
            raise ValueError(f'Expected one run: {session}/{pattern}, {note}; found {len(found)}')
        return found[0]

    def broadband(df):
        # Sum two broadband photodiodes, average over the three banks.
        return np.mean(np.column_stack([df[f'vis_tl_{i}']+df[f'vis_br_{i}']
                                        for i in (1,2,3)]), axis=1)

    # (a) Preliminary cloudy-juice shielding comparison: same nominal gain,
    # integration and measurement time, but acquisition interval changed.
    ax = axes[0,0]
    a_records = []
    for covered, session, darkpat, darknote, samplenote in [
        (False,'optimisation_20261213','dark_opt_01','Cloudy juice dark control','Cloudy juice scattering functionality test'),
        (True,'diagnostic_20261213','dark_diag_01','Covered cuvette dark control continuous acquisition','Covered cuvette continuous acquisition')]:
        dark = np.concatenate([broadband(load(session,f'{darkpat}_{mode}_*.csv',darknote).iloc[1:]) for mode in ('transmission','scattering')])
        t = broadband(load(session,'TEST_CLOUDY_transmission_*.csv',samplenote).iloc[1:])
        s = broadband(load(session,'TEST_CLOUDY_scattering_*.csv',samplenote).iloc[1:])
        values = [dark,t,s]
        means = [v.mean() for v in values]; sd = [v.std(ddof=1) for v in values]
        ax.bar(np.arange(3)+(.18 if covered else -.18), means, width=.34,
               yerr=sd, capsize=2, color=blue if covered else grey,
               label='Covered' if covered else 'Uncovered', error_kw={'lw':.8})
        for label,v in zip(('dark','transmission','scattering'),values):
            a_records.append({'covered':covered,'mode':label,'mean_counts':v.mean(),'sd_counts':v.std(ddof=1),'n':len(v)})
    ax.set_yscale('log'); ax.set_xticks(range(3)); ax.set_xticklabels(['Dark','Trans.','Scatter'])
    ax.set_ylabel('Broadband signal (counts)'); ax.set_ylim(45,36000)
    ax.legend(frameon=False,loc='upper center',ncol=2,columnspacing=.8)
    ax.set_title('(a) Ambient light rejection',loc='left',fontweight='bold')

    # (b) Main calibration and a preselected 20% orange cuvette, first ten
    # post-warm-up readings, no spectral imputation. Dark shown for both modes.
    ax=axes[0,1]; session='juice_20261213'
    for mode,colour in [('transmission',blue),('scattering',orange)]:
        for condition,pattern,marker,ls in [
            ('dark',f'dark_cal01_{mode}_*.csv','.',':'),
            ('water',f'reference_cal01_{mode}_*.csv','o','-'),
            ('orange',f'B1_Orange_020_R01_{mode}_*.csv','s','--')]:
            df=load(session,pattern).iloc[1:11]
            means=df[list(CHANNELS)].mean().to_numpy(); means=np.where(means>0,means,np.nan)
            # A shared dark colour distinguishes backgrounds from illuminated runs.
            ax.plot(WAVELENGTHS,means,marker=marker,ms=3,lw=1,ls=ls,
                    color=grey if condition=='dark' else colour,
                    alpha=.7 if condition=='dark' else 1,
                    label=(('Dark (T/S)' if mode=='transmission' else '_nolegend_') if condition=='dark'
                           else f'{condition.title()} ({"T" if mode=="transmission" else "S"})'))
    ax.set_yscale('log'); ax.set_xlabel('Nominal peak wavelength (nm)'); ax.set_ylabel('Raw signal (counts)')
    ax.legend(frameon=False,ncol=1,loc='upper right',fontsize=6.5)
    ax.set_title('(b) Optical signal range',loc='left',fontweight='bold')

    # (c) Dedicated covered water transmission repeatability test.
    ax=axes[1,0]; df=load('diagnostic_20261213','reference_diag_02_transmission_*.csv')
    c_records=[]
    ax.axvspan(.6,1.4,color='#e6e6e6',zorder=0)
    for ch,colour in [('fz',blue),('f3',orange),('fy',green)]:
        v=df[ch].to_numpy(dtype=float); mu=v[1:].mean(); cv=100*v[1:].std(ddof=1)/mu
        ax.plot(df['sample'],100*v/mu,marker='o',ms=2.6,lw=1,color=colour,label=f'{ch.upper()} ({cv:.2f}% CV)')
        c_records.append({'channel':ch,'post_warmup_mean':mu,'post_warmup_cv_pct':cv,'first_deviation_pct':100*(v[0]/mu-1)})
    ax.axhline(100,color=grey,lw=.7,ls=':'); ax.set_xlim(.5,21.5); ax.set_xticks([1,5,10,15,20]);
    ax.set_xlabel('Spectrum number'); ax.set_ylabel('Response / stable mean (%)')
    ax.legend(frameon=False,loc='upper right'); ax.set_title('(c) Water repeatability',loc='left',fontweight='bold')

    # (d) Noise-based SEM estimate for each long sample run. This assumes
    # independent stationary readings and does not measure calibration drift.
    # Relative to raw broadband mean, not the often near-zero net scatter.
    ax=axes[1,1]; d_records=[]; n=np.arange(1,21)
    for mode,colour in [('transmission',blue),('scattering',orange)]:
        cvs=[]; diffs=[]
        for p in sorted((raw/session).glob(f'B*_{mode}_sample_*.csv')):
            df=pd.read_csv(p).sort_values('sample')
            if len(df)!=21: continue
            if df['saturated_any'].astype(str).str.lower().isin(['true','1','yes']).any(): continue
            v=broadband(df.iloc[1:]); mu=v.mean()
            if mu<=0: continue
            cvs.append(100*v.std(ddof=1)/mu)
            diffs.append(100*abs(v[:10].mean()-mu)/mu)
        cvs=np.array(cvs); q=np.percentile(cvs,[25,50,75]); sem=q[:,None]/np.sqrt(n)
        ax.plot(n,sem[1],color=colour,lw=1.5,label=f'{mode.title()} (n={len(cvs)})')
        ax.fill_between(n,sem[0],sem[2],color=colour,alpha=.15,lw=0)
        d_records.append({'mode':mode,'n_long_runs':len(cvs),'median_sem_10_pct':sem[1,9],'median_sem_20_pct':sem[1,19], 'median_abs_10_vs_20_pct':np.median(diffs),'p90_abs_10_vs_20_pct':np.percentile(diffs,90)})
    for k in (10,20): ax.axvline(k,color=grey,lw=.7,ls='--')
    ax.set_yscale('log'); ax.set_xlim(1,20.3); ax.set_xticks([1,5,10,15,20]); ax.set_xlabel('Spectra averaged'); ax.set_ylabel('Estimated relative SEM (%)')
    ax.legend(frameon=False); ax.set_title('(d) Averaging trade-off',loc='left',fontweight='bold')
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.2,lw=.5); ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False)
    for ext in ('pdf','png'):
        fig.savefig(output/f'fig02_characterisation.{ext}',dpi=600)
    plt.close(fig)
    for name,records in [('shielding',a_records),('repeatability',c_records),('averaging',d_records)]:
        pd.DataFrame(records).to_csv(output/f'fig02_{name}_metrics.csv',index=False)
    print('Saved Figure 2 and numerical summaries to',output)


# Fixed juice colours and symbols, reused in later report figures.
JUICE_STYLES = {
    'Apple': ('#25834A', 'o'),
    'Cranberry': ('#C73545', 's'),
    'Orange': ('#E36B13', '^'),
    'Pineapple': ('#B18A00', 'D'),
    'Blackcurrant': ('#70419D', 'v'),
}


def figure_3(root, width_mm):
    """Compare calibrated channel responses at matched concentrations in B1."""
    import pandas as pd
    output = root / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / 'experiments' / 'processed' / 'features.csv')
    concentrations = (10, 20, 100)
    df = df.loc[(df['batch_id'] == 'B1') & df['fraction_pct'].isin(concentrations)].copy()
    if df['sample_id'].duplicated().any():
        raise ValueError('Duplicate physical samples in feature dataset.')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8,
                         'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,
                         'xtick.labelsize':7,'ytick.labelsize':7,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig, axes = plt.subplots(2, 3, sharex=True, sharey='row',
                            figsize=(width_mm/25.4, width_mm/25.4*.73))
    fig.subplots_adjust(left=.105,right=.98,top=.94,bottom=.21,wspace=.15,hspace=.22)
    records = []
    for row, (mode, prefix) in enumerate((('transmission','trans_A_'),('scattering','scatter_'))):
        columns = [prefix + ch for ch in CHANNELS]
        for col, concentration in enumerate(concentrations):
            ax = axes[row,col]
            ax.axhline(0, color='#777777', lw=.65, ls=':', zorder=0)
            for juice, (colour, marker) in JUICE_STYLES.items():
                group = df.loc[(df['fraction_pct'] == concentration) & (df['juice_type'] == juice)]
                if group.empty:
                    raise ValueError(f'Missing B1 group: {juice}, {concentration}%')
                values = group[columns].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan)
                means = values.mean().to_numpy(dtype=float)
                sds = values.std(ddof=1).to_numpy(dtype=float)
                counts = values.count().to_numpy()
                # NaNs break the line; no invalid measurements are imputed or bridged.
                ax.plot(WAVELENGTHS, means, color=colour, lw=1.05, zorder=2)
                full = counts == len(group)
                partial = (counts > 0) & ~full
                ax.plot(WAVELENGTHS[full], means[full], ls='none', marker=marker,
                        ms=3.1, color=colour, mew=.6, zorder=4)
                ax.plot(WAVELENGTHS[partial], means[partial], ls='none', marker=marker,
                        ms=3.6, mfc='white', mec=colour, mew=.9, zorder=4)
                uncertainty = counts >= 2
                ax.errorbar(WAVELENGTHS[uncertainty], means[uncertainty],
                            yerr=sds[uncertainty], fmt='none', ecolor=colour,
                            elinewidth=.75, capsize=1.5, capthick=.7, alpha=.85, zorder=3)
                for ch, wavelength, mean, sd, n in zip(CHANNELS,WAVELENGTHS,means,sds,counts):
                    records.append({'batch_id':'B1','juice_type':juice,'fraction_pct':concentration,
                                    'mode':mode,'channel':ch,'nominal_peak_nm':wavelength,
                                    'n_samples':len(group),'n_valid':n,'mean':mean,'replicate_sd':sd})
            panel = chr(ord('a')+3*row+col)
            ax.set_title(f'({panel}) {concentration}%',loc='left',fontweight='bold',pad=4)
            ax.set_xlim(390,875)
            ax.set_xticks([400,550,700,850])
            ax.grid(axis='y',alpha=.22,lw=.5)
            ax.set_axisbelow(True)
            for side in ('top','right'):
                ax.spines[side].set_visible(False)
            if col == 0:
                ax.set_ylabel('Apparent absorbance' if row == 0 else 'Excess scattering (counts)')
    fig.text(.54,.125,'Nominal peak wavelength (nm)',ha='center',va='center',fontsize=8)
    handles = [Line2D([0],[0],color=colour,marker=marker,lw=1.1,ms=4,label=juice)
               for juice,(colour,marker) in JUICE_STYLES.items()]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.52,.045),ncol=5,
               frameon=False,handlelength=1.6,columnspacing=1.0,handletextpad=.4)
    for ext in ('pdf','png'):
        fig.savefig(output/f'fig03_spectral_fingerprints.{ext}',dpi=600)
    plt.close(fig)
    pd.DataFrame(records).to_csv(output/'fig03_spectral_summary.csv',index=False,na_rep='')
    print(f'Saved Figure 3 ({len(df)} B1 samples) and spectral summaries to',output)



def figure_4(root, width_mm):
    """Concentration response for three preselected, well-lit spectral bands."""
    import pandas as pd
    output = root / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / 'experiments' / 'processed' / 'features.csv')
    if df['sample_id'].duplicated().any():
        raise ValueError('Duplicate sample IDs in feature dataset.')
    # Use the same channels for both modes. Blue, green and red coverage;
    # all three water-reference transmission signals pass the calibration QC.
    # No selection based on concentration correlation or model performance.
    bands = [('f3',475,'#1769AA'),('fy',555,'#25834A'),('f6',640,'#C73545')]
    batches = {'B1':('-','o'), 'B2':('--','^')}
    juices = list(JUICE_STYLES)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
                         'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,
                         'xtick.labelsize':7,'ytick.labelsize':7,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    fig, axes = plt.subplots(5,2,sharex=True,figsize=(width_mm/25.4,width_mm/25.4*1.22))
    fig.subplots_adjust(left=.15,right=.98,top=.93,bottom=.115,wspace=.32,hspace=.31)
    records=[]
    for row,juice in enumerate(juices):
        for col,(mode,prefix) in enumerate((('transmission','trans_A_'),('scattering','scatter_'))):
            ax=axes[row,col]
            ax.axhline(0,color='#777777',lw=.6,ls=':',zorder=0)
            for batch,(ls,marker) in batches.items():
                subset=df.loc[(df['juice_type']==juice)&(df['batch_id']==batch)]
                if subset.empty:
                    continue
                x=np.sort(subset['fraction_pct'].unique())
                for ch,nm,colour in bands:
                    field=prefix+ch
                    vals=pd.to_numeric(subset[field],errors='coerce').replace([np.inf,-np.inf],np.nan)
                    stats=(subset.assign(value=vals).groupby('fraction_pct')['value']
                           .agg(['mean','std','count','size']).reindex(x))
                    means=stats['mean'].to_numpy(float)
                    sd=stats['std'].to_numpy(float)
                    n=stats['count'].to_numpy(int)
                    total=stats['size'].to_numpy(int)
                    # Individual cuvettes shown at their true concentration, no jitter.
                    ax.scatter(subset['fraction_pct'],vals,s=8,marker=marker,color=colour,
                               alpha=.23,linewidths=0,zorder=1)
                    # Missing means remain NaN, so invalid concentrations break the line.
                    ax.plot(x,means,ls=ls,color=colour,lw=.9,zorder=2)
                    for mask,face in ((n==total,colour),((n>0)&(n<total),'white')):
                        ax.plot(x[mask],means[mask],ls='none',marker=marker,ms=3.2,
                                mfc=face,mec=colour,mew=.65,zorder=4)
                    ok=n>=2
                    ax.errorbar(x[ok],means[ok],yerr=sd[ok],fmt='none',ecolor=colour,
                                elinewidth=.65,capsize=1.5,capthick=.65,alpha=.8,zorder=3)
                    for c,mu,s,k,t in zip(x,means,sd,n,total):
                        records.append(dict(batch_id=batch,juice_type=juice,fraction_pct=c,
                                            mode=mode,channel=ch,nominal_peak_nm=nm,n_samples=t,
                                            n_valid=k,mean=mu,replicate_sd=s))
            panel=chr(ord('a')+2*row+col)
            ax.text(.025,.94,f'({panel})',transform=ax.transAxes,ha='left',va='top',
                    fontweight='bold',fontsize=8,zorder=6,
                    bbox=dict(fc='white',ec='none',alpha=.8,pad=.4))
            ax.set_xlim(0,105); ax.set_xticks([0,20,40,60,80,100])
            ax.grid(axis='y',alpha=.22,lw=.5); ax.set_axisbelow(True)
            for side in ('top','right'): ax.spines[side].set_visible(False)
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if col==0:
                ax.set_ylabel(juice,fontweight='bold',fontsize=8)
    axes[0,0].set_title('Apparent absorbance',fontweight='bold',pad=7)
    axes[0,1].set_title('Excess scattering (counts)',fontweight='bold',pad=7)
    fig.text(.565,.078,'Juice concentration (%)',ha='center',va='center',fontsize=8)
    handles=[Line2D([0],[0],color=c,lw=1.3,label=f'{nm} nm') for _,nm,c in bands]
    handles += [Line2D([0],[0],color='#444444',ls=ls,marker=marker,ms=4,lw=1.1,label=f'Box {batch[-1]}')
                for batch,(ls,marker) in batches.items()]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.54,.027),ncol=5,
               frameon=False,handlelength=1.7,columnspacing=1.15,handletextpad=.4)
    for ext in ('pdf','png'):
        fig.savefig(output/f'fig04_concentration_response.{ext}',dpi=600)
    plt.close(fig)
    pd.DataFrame(records).to_csv(output/'fig04_concentration_summary.csv',index=False,na_rep='')
    print(f'Saved Figure 4 ({len(df)} samples) and concentration summaries to',output)



def _ml_plot_style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
                         'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,
                         'xtick.labelsize':7,'ytick.labelsize':7,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})


def figure_5(root, width_mm):
    """Pooled five-class held-out evaluation, identical samples across modes."""
    import pandas as pd
    from matplotlib.colors import Normalize
    output = root / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(root/'models'/'test_predictions.csv')
    m = pd.read_csv(root/'models'/'model_metrics.csv')
    p = p.loc[(p.experiment=='pooled') & (p.evaluation=='test')]
    m = m.loc[(m.experiment=='pooled') & (m.evaluation=='test')].set_index('feature_set')
    modes = ['transmission','scattering','combined']
    classes = list(JUICE_STYLES)
    abbrev = ['Ap','Cr','Or','Pi','Bl']
    matrices = []
    samples = []
    for mode in modes:
        q = p.loc[p.feature_set==mode].copy().sort_values('sample_id')
        if q.empty or q.sample_id.duplicated().any():
            raise ValueError(f'Invalid held-out predictions for {mode}')
        if not set(q.true_juice_type).issubset(classes) or not set(q.predicted_juice_type).issubset(classes):
            raise ValueError('Unexpected juice label')
        if len(q)!=int(m.loc[mode,'n_test']):
            raise ValueError('Metrics/prediction count mismatch')
        if samples and not q[['sample_id','true_juice_type','true_fraction_pct']].reset_index(drop=True).equals(samples[0][['sample_id','true_juice_type','true_fraction_pct']].reset_index(drop=True)):
            raise ValueError('Different test samples across modalities')
        samples.append(q)
        mat = pd.crosstab(q.true_juice_type,q.predicted_juice_type).reindex(index=classes,columns=classes,fill_value=0).to_numpy()
        matrices.append(mat)
    vmax = max(mat.max() for mat in matrices)
    norm = Normalize(0,vmax)
    all_y = p.predicted_fraction_pct.to_numpy(float)
    if not np.isfinite(all_y).all():
        raise ValueError('Non-finite regression predictions')
    lo = min(-5, np.floor(all_y.min()/10)*10 - 5)
    hi = max(105, np.ceil(all_y.max()/10)*10)
    _ml_plot_style()
    previous_unicode_minus = plt.rcParams['axes.unicode_minus']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2,3,figsize=(width_mm/25.4,width_mm/25.4*.78))
    fig.subplots_adjust(left=.115,right=.91,top=.88,bottom=.19,wspace=.24,hspace=.49)
    for col,(mode,q,mat) in enumerate(zip(modes,samples,matrices)):
        ax=axes[0,col]
        row=m.loc[mode]
        im=ax.imshow(mat,cmap='Blues',norm=norm,interpolation='nearest')
        ax.set_xticks(range(5),abbrev)
        ax.set_yticks(range(5),abbrev if col==0 else ['']*5)
        ax.tick_params(length=0,pad=2)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=7.5,
                        color='white' if mat[i,j]>vmax*.55 else '#17263b')
        ax.set_title(f'({chr(97+col)}) {mode.title()}\nAccuracy: {row.classification_accuracy:.1%}',fontsize=8,pad=5)
        ax.set_xlabel('Predicted juice',labelpad=2)
        if col==0: ax.set_ylabel('True juice')
        for spine in ax.spines.values(): spine.set_visible(False)
        ax=axes[1,col]
        ax.plot([lo,hi],[lo,hi],color='#777777',ls='--',lw=.8,zorder=0)
        for juice,(colour,marker) in JUICE_STYLES.items():
            g=q.loc[q.true_juice_type==juice]
            ax.scatter(g.true_fraction_pct,g.predicted_fraction_pct,c=colour,marker=marker,
                       s=15,alpha=.82,linewidths=.25,edgecolors='white',zorder=3)
        ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([0,50,100]); ax.set_yticks([0,50,100])
        if lo<=-20: ax.set_yticks([-20,0,50,100])
        if col: ax.tick_params(labelleft=False)
        ax.set_title(f'({chr(100+col)}) {mode.title()}\nMAE: {row.regression_mae:.1f}',fontsize=8,pad=5)
        ax.set_xlabel('Actual (%)')
        if col==0: ax.set_ylabel('Predicted (%)')
        ax.grid(alpha=.22,lw=.5); ax.set_axisbelow(True)
        for side in ('top','right'): ax.spines[side].set_visible(False)
    cax=fig.add_axes([.932,.57,.018,.29])
    cbar=fig.colorbar(im,cax=cax,ticks=sorted(set(range(0,int(vmax)+1,2)) | {int(vmax)}))
    cbar.set_label('Samples',labelpad=3,fontsize=7)
    cbar.ax.tick_params(labelsize=7,length=2)
    fig.text(.51,.105,'MAE in percentage points',ha='center',va='center',fontsize=7.5)
    handles=[Line2D([0],[0],color=c,marker=marker,ls='none',ms=4.5,label=f'{juice} ({abbr})')
             for (juice,(c,marker)),abbr in zip(JUICE_STYLES.items(),abbrev)]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.51,.048),ncol=5,
               frameon=False,handlelength=.9,columnspacing=.85,handletextpad=.25,fontsize=7)
    for ext in ('pdf','png'):
        fig.savefig(output/f'fig05_ml_performance.{ext}',dpi=600)
    plt.close(fig)
    plt.rcParams['axes.unicode_minus'] = previous_unicode_minus
    print(f'Saved Figure 5 ({len(samples[0])} held-out samples) to',output)


def figure_6(root, width_mm):
    """Compare the same Box 1 models on held-out B1 and independent B2."""
    import pandas as pd
    output = root / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(root/'models'/'all_experiment_metrics.csv')
    m = m.loc[m.experiment=='batch_transfer'].set_index(['evaluation','feature_set'])
    modes = ['transmission','scattering','combined']
    _ml_plot_style()
    fig,axes=plt.subplots(1,2,figsize=(width_mm/25.4,width_mm/25.4*.48))
    fig.subplots_adjust(left=.1,right=.98,top=.88,bottom=.25,wspace=.34)
    x=np.arange(3); w=.34
    styles=[('within_B1','#1769AA','Box 1 → Box 1'),('cross_B2','#E36B13','Box 1 → Box 2')]
    for ax,field,title,ylabel,fmt in zip(axes,['classification_macro_f1','regression_mae'],
                 ['(a) Classification','(b) Concentration regression'],['Macro F1','MAE (percentage points)'],['.3f','.1f']):
        maxval=0
        for j,(evaluation,colour,label) in enumerate(styles):
            v=np.array([m.loc[(evaluation,mode),field] for mode in modes],float)
            if not np.isfinite(v).all(): raise ValueError('Invalid batch transfer metric')
            bars=ax.bar(x+(j-.5)*w,v,width=w,color=colour,label=label,edgecolor='white',linewidth=.4)
            maxval=max(maxval,v.max())
            for bar,value in zip(bars,v):
                ax.annotate(format(value,fmt),(bar.get_x()+bar.get_width()/2,value),xytext=(0,3),
                            textcoords='offset points',ha='center',va='bottom',fontsize=7)
        ax.set_xticks(x,['Trans.','Scatter.','Combined']); ax.set_ylabel(ylabel)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.set_ylim(0,1 if field=='classification_macro_f1' else maxval*1.22)
        ax.grid(axis='y',alpha=.22,lw=.5); ax.set_axisbelow(True)
        for side in ('top','right'): ax.spines[side].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    n1=int(m.loc[('within_B1','transmission'),'n_test']); n2=int(m.loc[('cross_B2','transmission'),'n_test'])
    fig.legend(handles,[f'{labels[0]} (n={n1})',f'{labels[1]} (n={n2})'],loc='center',
               bbox_to_anchor=(.54,.064),ncol=2,frameon=False,fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(output/f'fig06_cross_batch.{ext}',dpi=600)
    plt.close(fig)
    print('Saved Figure 6 (same Box 1 models, two test sets) to',output)


FIGURES = {1: figure_1, 2: figure_2, 3: figure_3, 4: figure_4, 5: figure_5, 6: figure_6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--figure', type=int, choices=sorted(FIGURES))
    group.add_argument('--all', action='store_true')
    parser.add_argument('--width-mm', type=float, default=170)
    args = parser.parse_args()
    if args.width_mm <= 0:
        parser.error('--width-mm must be positive')
    for number in sorted(FIGURES) if args.all else [args.figure]:
        FIGURES[number](ROOT,args.width_mm)


if __name__ == '__main__':
    main()
