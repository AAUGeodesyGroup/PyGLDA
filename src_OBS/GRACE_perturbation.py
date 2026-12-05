import sys

sys.path.append('../')

import numpy as np
import h5py
from src_GHM.GeoMathKit import GeoMathKit
import os
from pathlib import Path
from datetime import datetime
from src_OBS.obs_auxiliary import obs_auxiliary


class GRACE_perturbed_obs:

    def __init__(self, ens=30, basin_name='MDB'):
        self.ens = ens
        self.basin_name = basin_name
        self.TWS = None
        self.obs_aux = None
        '''observation-error options (DA_setting.json obs.GRACE; the defaults keep the published behaviour)'''
        self._cov_file = None             # obs_cov_file: covariance per epoch from this file instead of <basin>_cov.hdf5
        self._perturbation = 'full'       # obs_perturbation: 'full' (multivariate with R) or 'diagonal' (diag(R) only)
        self._centering = False           # obs_perturbation_centering: members minus their ensemble-mean perturbation
        pass

    def configure_error(self, cov_file=None, perturbation='full', centering=False):
        """observation error of the perturbed observations: cov_file (an hdf5 file with 'data' (n, nunit, nunit) and
        'time_epoch' like <basin>_cov.hdf5; it then also gives the R of the filter), perturbation 'full' or 'diagonal',
        centering True: the perturbations of the members have zero mean in every epoch and unit"""
        if perturbation not in ('full', 'diagonal'):
            raise ValueError('PyGLDA v1: obs_perturbation must be "full" or "diagonal" (got %r)' % perturbation)
        self._cov_file = str(cov_file) if cov_file else None
        self._perturbation = perturbation
        self._centering = bool(centering)
        return self

    def configure_dir(self, input_dir='/media/user/My Book/Fan/src_OBS/output',
                      obs_dir='/media/user/My Book/Fan/src_OBS/obs'):

        self._input_dir = Path(input_dir)
        self._obs_dir = Path(obs_dir)
        return self

    def configure_obs_aux(self, obs_aux: obs_auxiliary):
        '''get a complete time list for all ESA simulation dataset'''
        self.obs_aux = obs_aux
        return self

    def perturb_TWS(self):

        in_dir = self._input_dir

        '''signal'''
        signal_fn = in_dir / ('%s_signal.hdf5' % self.basin_name)
        S_h5fn = h5py.File(signal_fn, 'r')

        '''cov'''
        cov_fn = Path(self._cov_file) if self._cov_file else in_dir / ('%s_cov.hdf5' % self.basin_name)
        C_h5fn = h5py.File(cov_fn, 'r')

        # basin_num = len(list(S_h5fn.keys())) - 1
        basin_num = np.shape(S_h5fn['sub_basin_area'][:])[0]

        self.TWS = {}

        time_epochs_1 = list(S_h5fn['time_epoch'][:].astype('str'))
        time_epochs_2 = list(C_h5fn['time_epoch'][:].astype('str'))

        TWS = []
        un_TWS = []
        COV = []
        new_time = []
        time_duration = []
        print('')
        print('Start to perturb GRACE to obtain appropriate observations...')

        Time_list = self.obs_aux.getTimeReference()['time_epoch']
        Time_duration_list = self.obs_aux.getTimeReference()['duration']

        '''get covariance matrix: this is static for ESA simulation data'''
        if len(np.shape(C_h5fn['data'])) == 2:
            '''this indicates a static cov'''
            cov = C_h5fn['data']
            isStaticCov= True
        else:
            isStaticCov = False

        for count, time in enumerate(Time_list):
            '''check if this time exists'''
            if time not in time_epochs_1:
                continue
            '''confirm data consistency'''
            index = time_epochs_1.index(time)
            if self._cov_file:                     # external covariance: its own epoch list
                if time not in time_epochs_2:
                    raise KeyError('PyGLDA v1: epoch %s not in obs_cov_file %s' % (time, cov_fn))
                index_c = time_epochs_2.index(time)
            else:
                assert time_epochs_1[index] == time_epochs_2[index] == time
                index_c = index

            '''obtain the TWS of each basin'''
            a = []
            # print(basin_num)
            for id in range(1, basin_num + 1):
                a.append(S_h5fn['sub_basin_%d' % id][index])
            a = np.array(a)

            '''obtain the COV'''
            if isStaticCov:
                mcov = cov
            else:
                mcov = C_h5fn['data'][index_c]
            if self._cov_file and np.shape(mcov) != (basin_num, basin_num):
                raise ValueError('PyGLDA v1: obs_cov_file %s has %s units per epoch, the units have %d'
                                 % (cov_fn, np.shape(mcov), basin_num))
            pcov = np.diag(np.diag(mcov)) if self._perturbation == 'diagonal' else mcov    # covariance of the draws

            '''perturb the signal (run.seed: member k at epoch t from its own stream, src_FlowControl/run_context.py)'''
            from src_FlowControl import run_context as _rc
            if _rc.get_seed() is not None:
                rows = []
                for i in range(self.ens):
                    g = _rc.rng('obs', i + 1, time)
                    if basin_num == 1:
                        rows.append([g.normal(a[0], np.sqrt(np.ravel(pcov)[0]))])
                    else:
                        rows.append(g.multivariate_normal(a, pcov))
                perturbed_TWS = np.array(rows)
            elif basin_num == 1:
                '''in case there is only one subbasin'''
                perturbed_TWS = np.random.normal(a, np.sqrt(pcov), self.ens)[:, None]
            else:
                perturbed_TWS = np.random.multivariate_normal(a, pcov, self.ens)
            if self._centering:
                '''members minus their mean perturbation: the ensemble mean of the observations is the observation'''
                perturbed_TWS = perturbed_TWS - (np.mean(perturbed_TWS, axis=0) - a)

            new_time.append(time)
            COV.append(mcov)
            un_TWS.append(a)
            TWS.append(perturbed_TWS)
            time_duration.append(Time_duration_list[count])
            # print(Time_duration_list[count])
            pass

        self.TWS['time'] = new_time
        self.TWS['cov'] = COV
        self.TWS['unperturbation'] = np.array(un_TWS)
        self.TWS['ens'] = np.array(TWS)
        self.TWS['duration'] = time_duration

        print('Finished: %s' % datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        return self

    def remove_temporal_mean(self):

        meanTWs = np.mean(self.TWS['unperturbation'], 0)

        self.TWS['ens'] -= meanTWs
        self.TWS['unperturbation'] -= meanTWs
        return self

    def add_temporal_mean(self, fn: str):

        hh = h5py.File(Path(fn), 'r')
        mean = hh['mean_ensemble'][:]

        self.TWS['ens'] += mean
        self.TWS['unperturbation'] += mean
        return self

    def save(self):
        """
        Save the data
        """

        fn = self._obs_dir / ('%s_obs_GRACE.hdf5' % self.basin_name)

        obs = h5py.File(fn, 'w')

        obs.create_dataset(name='cov', data=self.TWS['cov'])

        dt = h5py.special_dtype(vlen=str)
        obs.create_dataset('time_epoch', data=self.TWS['time'], dtype=dt)

        if 'duration' in self.TWS.keys():  # TODO: to be removed oneday
            obs.create_dataset('duration', data=self.TWS['duration'], dtype=dt)

        '''record sub-basin area information'''
        signal_fn = self._input_dir / ('%s_signal.hdf5' % self.basin_name)
        S_h5fn = h5py.File(signal_fn, 'r')
        obs.create_dataset('sub_basin_area', data=S_h5fn['sub_basin_area'][:])
        S_h5fn.close()

        for i in np.arange(self.ens + 1):
            if i == 0:
                obs.create_dataset(name='ens_%s' % i, data=self.TWS['unperturbation'])
            else:
                obs.create_dataset(name='ens_%s' % i, data=self.TWS['ens'][:, i - 1, :])
                pass

        obs.close()
        pass


def demo3():
    from src_OBS.obs_auxiliary import aux_ESAsing_5daily
    # ob = GRACE_obs(ens=30, basin_name='MDB')
    ob = GRACE_perturbed_obs(ens=30, basin_name='Brahmaputra3subbasins')
    ob.configure_dir(input_dir='/media/user/My Book/Fan/ESA_SING/TestRes',
                     obs_dir='/media/user/My Book/Fan/ESA_SING/TestRes/obs')
    day_begin = '2003-09-01'
    day_end = '2006-12-31'
    obs_aux = aux_ESAsing_5daily().setTimeReference(day_begin=day_begin, day_end=day_end,
                                                    dir_in='/media/user/My Book/Fan/ESA_SING/ESA_5daily')
    ob.configure_obs_aux(obs_aux=obs_aux)
    # ob.perturb_TWS().save()
    ob.perturb_TWS().save()
    pass


def demo4():
    from src_OBS.obs_auxiliary import aux_ESAsing_5daily
    """
    It is assumed that the date increases at daily basis.
    This tool helps to decide when and how the update takes place
    """
    day_begin = '2003-09-01'
    day_end = '2006-12-31'
    obs_aux12 = aux_ESAsing_5daily().setTimeReference(day_begin=day_begin, day_end=day_end,
                                                      dir_in='/media/user/My Book/Fan/ESA_SING/ESA_5daily')

    '''configure time period'''
    daylist = GeoMathKit.dayListByDay(begin='2004-01-01',
                                      end='2005-01-01')

    '''configure observation reference'''
    obs_aux = obs_aux12.getTimeReference().copy()
    duration = obs_aux['duration']
    data_first = []
    data_end = []
    for data in duration:
        a, b = data.split('_')
        data_first.append(datetime.strptime(a, "%Y-%m-%d"))
        data_end.append(datetime.strptime(b, "%Y-%m-%d"))
        pass

    ''''''
    NewRecord = []
    KeepRecord = []
    AssimilationRecord = []
    AssimilationInfo = []

    newRecord = False
    keepRecord = False
    assimilation = False

    nod = 0
    dates_in_list = []

    '''find the match of the first data set'''
    data_index = None
    for day in daylist:
        if day in data_first:
            data_index = data_first.index(day)
            break

    assert data_index is not None
    current_index = data_index

    '''start loop'''
    for day in daylist:
        if day == data_first[data_index]:
            newRecord = True
            keepRecord = True

            current_index = data_index
            data_index += 1
            nod = 1
            dates_in_list = [day]

        else:
            newRecord = False

            if data_end[current_index] >= day > data_first[current_index]:
                keepRecord = True
                nod += 1
                dates_in_list.append(day)
            else:
                keepRecord = False

        if day == data_end[current_index]:
            assimilation = True
            time_epoch = obs_aux['time_epoch'][current_index]
            number_of_days = nod
            AssimilationInfo.append([time_epoch, dates_in_list, current_index])
        else:
            assimilation = False

        NewRecord.append(newRecord)
        KeepRecord.append(keepRecord)
        AssimilationRecord.append(assimilation)

    return {'NewRecord': NewRecord,
            'KeepRecord': KeepRecord,
            'AssimilationRecord': AssimilationRecord,
            'AssimilationInfo': AssimilationInfo}


def visualization():
    import pygmt
    from datetime import datetime
    fn = '/media/user/My Book/Fan/ESA_SING/TestRes/obs/Brahmaputra3subbasins_obs_GRACE.hdf5'
    # fn = '/home/user/test/obs/Brahmaputra_obs_GRACE.hdf5'

    ens_all = 30

    obs = h5py.File(fn, 'r')

    time_epoch = obs['time_epoch'][:].astype('str')

    time = []

    for tt in time_epoch:
        hh = datetime.strptime(tt, '%Y-%m-%d')
        time.append(hh.year + (hh.month - 1) / 12 + hh.day / 365.25)
        pass

    time = np.array(time)

    basin_num = len(obs['cov'][0, 0])

    fig = pygmt.Figure()
    for id in range(basin_num):

        dd = obs['ens_%s' % 0][:, id]

        dmax = np.max(dd) * 1.3
        dmin = np.min(dd) * 1.3
        sp_1 = int(np.round((dmax - dmin) / 10))
        if sp_1 == 0:
            sp_1 = 0.5
        sp_2 = sp_1 * 2

        fig.basemap(region=[time[0] - 0.2, time[-1] + 0.2, dmin, dmax], projection='X12c/3c',
                    frame=["WSne+tbasin_%s" % (id + 1), "xa2f1", 'ya%df%d+lwater [mm]' % (sp_2, sp_1)])

        for ens in np.arange(ens_all + 1):
            vv = obs['ens_%s' % ens][:, id]

            if ens == 1:
                fig.plot(x=time, y=vv, pen="0.3p,grey", label='Perturbed src_OBS')
            else:
                fig.plot(x=time, y=vv, pen="0.3p,grey")

        ens = 0
        vv = obs['ens_%s' % ens][:, id]
        fig.plot(x=time, y=vv, pen="0.8p,blue", label='Unperturbed src_OBS')

        fig.legend(position='jTR', box='+gwhite+p0.5p')
        fig.shift_origin(yshift='-4.5c')

        pass

    # fig.savefig('result.png')
    fig.show()
    pass


if __name__ == '__main__':
    # demo3()
    visualization()
